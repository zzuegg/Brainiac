package io.github.zzuegg.brainiac.backend.cpu;

import java.util.concurrent.ForkJoinPool;
import java.util.concurrent.ForkJoinTask;
import java.util.concurrent.RecursiveAction;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.concurrent.atomic.AtomicIntegerArray;
import java.util.concurrent.atomic.AtomicReference;
import java.util.concurrent.locks.LockSupport;
import java.util.concurrent.locks.ReentrantLock;

/**
 * Splits loops over a shared fork-join pool. Work is only split when it is large enough
 * to pay for the hand-off, and every split computes each output value in the same order
 * as a single thread would, so results do not depend on the number of threads.
 *
 * <p>The number of threads is read once from the system property
 * {@code brainiac.cpu.threads} and defaults to the number of available processors.
 *
 * <p>A loop split from a thread outside the pools goes to a {@link Team} of threads that spin
 * for a while between loops instead of parking ({@code brainiac.cpu.spinMicros}, default
 * 2000): generating a token runs a hundred or more small products one after another, and a
 * fork-join pool's workers park between them and take tens of microseconds to wake. Loops
 * split while the team is busy, or from inside a pool, go to the fork-join pool as before.
 */
final class Parallel {

    /**
     * Rough number of floating-point operations below which splitting is not worth it.
     * Tunable with {@code -Dbrainiac.cpu.minWork}; the default was picked with the
     * benchmark harness.
     */
    private static final long MIN_WORK_PER_TASK = Long.getLong("brainiac.cpu.minWork", 1L << 20);

    private static final int THREADS = threadCount();
    private static final ForkJoinPool POOL = THREADS > 1 ? new ForkJoinPool(THREADS) : null;
    private static final long SPIN_NANOS = 1000L * Long.getLong("brainiac.cpu.spinMicros", 2000);
    private static final Team TEAM = THREADS > 1 && SPIN_NANOS > 0 ? new Team(THREADS - 1) : null;

    /** A loop body over the index range {@code [from, to)}. */
    @FunctionalInterface
    interface Range {
        void run(int from, int to);
    }

    private Parallel() {
    }

    static int threads() {
        return THREADS;
    }

    /**
     * Runs {@code body} over {@code [0, n)}, split into parallel chunks if the total work
     * is large enough.
     *
     * @param n the number of items
     * @param workPerItem rough cost of one item, in floating-point operations
     * @param body the loop body
     */
    static void forRange(int n, long workPerItem, Range body) {
        if (n <= 0) {
            return;
        }
        long total = n * Math.max(1, workPerItem);
        int tasks = (int) Math.min(Math.min(n, (long) THREADS * 4), total / MIN_WORK_PER_TASK);
        if (POOL == null || tasks < 2) {
            body.run(0, n);
            return;
        }
        // When already called from a saturated outer ForkJoinPool (e.g. parallel MoE experts),
        // avoid nested oversubscription across TEAM + POOL (which would spawn 3x threads).
        ForkJoinPool callerPool = ForkJoinTask.getPool();
        if (callerPool != null && callerPool != POOL
                && callerPool.getActiveThreadCount() >= Math.max(2, THREADS / 2)) {
            body.run(0, n);
            return;
        }
        int grain = Math.ceilDiv(n, tasks);
        if (callerPool == null && TEAM != null && TEAM.run(body, n, grain)) {
            return;
        }
        Split task = new Split(body, 0, n, grain);
        if (ForkJoinTask.getPool() == POOL) {
            task.invoke();
        } else {
            POOL.invoke(task);
        }
    }

    private static int threadCount() {
        String configured = System.getProperty("brainiac.cpu.threads");
        if (configured != null) {
            try {
                return Math.max(1, Integer.parseInt(configured.trim()));
            } catch (NumberFormatException e) {
                throw new IllegalArgumentException("brainiac.cpu.threads must be a number, got " + configured, e);
            }
        }
        int cpus = Runtime.getRuntime().availableProcessors();
        // On high-thread-count SMT CPUs (> 16 logical threads), busy-spinning every logical thread
        // leaves no headroom for OS/GPU driver threads and triggers scheduler preemption stalls
        // (especially on dual-CCD X3D CPUs); half the logical threads (at least 16) saturates
        // memory bandwidth cleanly without spin-wait contention.
        return cpus > 16 ? Math.max(16, cpus / 2) : Math.max(1, cpus);
    }

    private static final class Split extends RecursiveAction {

        private static final long serialVersionUID = 1L;

        private final transient Range body;
        private final int from;
        private final int to;
        private final int grain;

        Split(Range body, int from, int to, int grain) {
            this.body = body;
            this.from = from;
            this.to = to;
            this.grain = grain;
        }

        @Override
        protected void compute() {
            if (to - from <= grain) {
                body.run(from, to);
                return;
            }
            int mid = from + (to - from) / 2;
            invokeAll(new Split(body, from, mid, grain), new Split(body, mid, to, grain));
        }
    }

    /** One loop handed to the {@link Team}: its chunks are claimed one at a time by whoever comes first. */
    private static final class Job {
        final Range body;
        final int n;
        final int grain;
        final int chunks;
        final AtomicInteger next = new AtomicInteger();
        final AtomicInteger pending;
        final AtomicReference<Throwable> failure = new AtomicReference<>();

        Job(Range body, int n, int grain) {
            this.body = body;
            this.n = n;
            this.grain = grain;
            this.chunks = Math.ceilDiv(n, grain);
            this.pending = new AtomicInteger(chunks);
        }

        /** Runs chunks until none is left. */
        void work() {
            for (int c = next.getAndIncrement(); c < chunks; c = next.getAndIncrement()) {
                try {
                    if (failure.get() == null) {
                        body.run(c * grain, Math.min(n, (c + 1) * grain));
                    }
                } catch (Throwable t) {
                    failure.compareAndSet(null, t);
                } finally {
                    pending.decrementAndGet();
                }
            }
        }
    }

    /**
     * Threads that take part in every loop the caller hands them, the caller too. Between loops
     * each spins for {@link #SPIN_NANOS}, then parks until the next. Each chunk is one call of the
     * loop body, as with the fork-join pool, so results do not depend on who runs it.
     */
    private static final class Team {

        private final ReentrantLock lock = new ReentrantLock();
        private final Thread[] workers;
        private final AtomicIntegerArray parked;
        private volatile Job current;

        Team(int size) {
            workers = new Thread[size];
            parked = new AtomicIntegerArray(size);
            for (int i = 0; i < size; i++) {
                int index = i;
                workers[i] = Thread.ofPlatform().daemon().name("brainiac-cpu-" + i).unstarted(() -> loop(index));
                workers[i].start();
            }
        }

        /** Runs the loop on the team, or returns false when it is busy or this is one of its threads. */
        boolean run(Range body, int n, int grain) {
            if (lock.isHeldByCurrentThread() || Thread.currentThread().getName().startsWith("brainiac-cpu-")
                    || !lock.tryLock()) {
                return false;
            }
            try {
                Job job = new Job(body, n, grain);
                current = job;
                for (int i = 0; i < workers.length; i++) {
                    if (parked.get(i) != 0) {
                        LockSupport.unpark(workers[i]);
                    }
                }
                job.work();
                while (job.pending.get() > 0) {
                    Thread.onSpinWait();
                }
                Throwable t = job.failure.get();
                if (t instanceof RuntimeException e) {
                    throw e;
                }
                if (t instanceof Error e) {
                    throw e;
                }
                if (t != null) {
                    throw new IllegalStateException(t);
                }
                return true;
            } finally {
                lock.unlock();
            }
        }

        private void loop(int index) {
            Job seen = null;
            long idle = System.nanoTime();
            while (true) {
                Job job = current;
                if (job != seen) {
                    seen = job;
                    job.work();
                    idle = System.nanoTime();
                } else if (System.nanoTime() - idle < SPIN_NANOS) {
                    Thread.onSpinWait();
                } else {
                    parked.set(index, 1);
                    if (current == seen) {
                        LockSupport.park(this);
                    }
                    parked.set(index, 0);
                    idle = System.nanoTime();
                }
            }
        }
    }
}

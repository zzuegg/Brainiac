package io.github.zzuegg.brainiac.backend.vulkan;

import static org.lwjgl.system.MemoryStack.stackPush;
import static org.lwjgl.vulkan.VK12.*;

import org.lwjgl.vulkan.EXTSubgroupSizeControl;
import org.lwjgl.vulkan.KHRCooperativeMatrix;
import org.lwjgl.vulkan.KHRShaderIntegerDotProduct;
import org.lwjgl.vulkan.VkPhysicalDeviceShaderIntegerDotProductFeaturesKHR;
import org.lwjgl.vulkan.VkPhysicalDeviceShaderIntegerDotProductPropertiesKHR;
import org.lwjgl.vulkan.VkPhysicalDeviceProperties2;
import org.lwjgl.vulkan.VkPhysicalDeviceVulkan11Properties;
import org.lwjgl.vulkan.VkQueryPoolCreateInfo;
import org.lwjgl.vulkan.VkPhysicalDeviceSubgroupSizeControlFeaturesEXT;
import org.lwjgl.vulkan.VkPhysicalDeviceSubgroupSizeControlPropertiesEXT;
import org.lwjgl.vulkan.VkPipelineShaderStageRequiredSubgroupSizeCreateInfoEXT;
import org.lwjgl.vulkan.VkCooperativeMatrixPropertiesKHR;
import org.lwjgl.vulkan.VkExtensionProperties;
import org.lwjgl.vulkan.EXTMemoryBudget;
import org.lwjgl.vulkan.VkPhysicalDeviceMemoryBudgetPropertiesEXT;
import org.lwjgl.vulkan.VkPhysicalDeviceMemoryProperties2;
import org.lwjgl.vulkan.VkPhysicalDeviceCooperativeMatrixFeaturesKHR;

import java.io.IOException;
import java.io.InputStream;
import java.io.UncheckedIOException;
import java.lang.foreign.MemorySegment;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.IntBuffer;
import java.nio.LongBuffer;
import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.Comparator;
import java.util.HashMap;
import java.util.HashSet;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Set;
import java.util.concurrent.ConcurrentLinkedQueue;

import org.lwjgl.PointerBuffer;
import org.lwjgl.system.MemoryStack;
import org.lwjgl.system.MemoryUtil;
import org.lwjgl.vulkan.EXTDebugUtils;
import org.lwjgl.vulkan.VkApplicationInfo;
import org.lwjgl.vulkan.VkBufferCopy;
import org.lwjgl.vulkan.VkBufferCreateInfo;
import org.lwjgl.vulkan.VkBufferDeviceAddressInfo;
import org.lwjgl.vulkan.VkCommandBuffer;
import org.lwjgl.vulkan.VkCommandBufferAllocateInfo;
import org.lwjgl.vulkan.VkCommandBufferBeginInfo;
import org.lwjgl.vulkan.VkCommandPoolCreateInfo;
import org.lwjgl.vulkan.VkComputePipelineCreateInfo;
import org.lwjgl.vulkan.VkDebugUtilsMessengerCallbackDataEXT;
import org.lwjgl.vulkan.VkDebugUtilsMessengerCreateInfoEXT;
import org.lwjgl.vulkan.VkDevice;
import org.lwjgl.vulkan.VkDeviceCreateInfo;
import org.lwjgl.vulkan.VkDeviceQueueCreateInfo;
import org.lwjgl.vulkan.VkFenceCreateInfo;
import org.lwjgl.vulkan.VkInstance;
import org.lwjgl.vulkan.VkInstanceCreateInfo;
import org.lwjgl.vulkan.VkMemoryAllocateFlagsInfo;
import org.lwjgl.vulkan.VkMemoryAllocateInfo;
import org.lwjgl.vulkan.VkMemoryBarrier;
import org.lwjgl.vulkan.VkMemoryRequirements;
import org.lwjgl.vulkan.VkPhysicalDevice;
import org.lwjgl.vulkan.VkPhysicalDeviceFeatures2;
import org.lwjgl.vulkan.VkPhysicalDeviceMemoryProperties;
import org.lwjgl.vulkan.VkPhysicalDeviceProperties;
import org.lwjgl.vulkan.VkPhysicalDeviceVulkan11Features;
import org.lwjgl.vulkan.VkPhysicalDeviceVulkan12Features;
import org.lwjgl.vulkan.VkPipelineLayoutCreateInfo;
import org.lwjgl.vulkan.VkPipelineShaderStageCreateInfo;
import org.lwjgl.vulkan.VkPushConstantRange;
import org.lwjgl.vulkan.VkQueue;
import org.lwjgl.vulkan.VkQueueFamilyProperties;
import org.lwjgl.vulkan.VkShaderModuleCreateInfo;
import org.lwjgl.vulkan.VkSubmitInfo;

/**
 * The Vulkan objects behind {@link VulkanBackend}: one device and compute queue, memory
 * pools, compute pipelines and command recording.
 *
 * <p>Shaders reach buffers through device addresses passed as push constants
 * (buffer device address, core in Vulkan 1.2), so there are no descriptor sets. Commands
 * are recorded into a command buffer and submitted in batches; a memory barrier is inserted
 * only before a command that reads or writes memory an earlier command wrote (or writes
 * memory one read) since the last barrier, so independent commands may overlap.
 *
 * <p>Device memory comes in large blocks, each bound to one buffer; storages get slots of
 * those blocks, pooled by rounded size, which keeps the number of Vulkan allocations small.
 * Not thread-safe: the backend calls it under its own lock, except {@link #free}, which the
 * cleaner thread may call.
 */
final class VkContext {

    /** The size of the push constant block every pipeline declares. */
    static final int PUSH_BYTES = 128;
    /** Slots up to this size are carved from shared chunks; larger ones are ranges of {@link Arenas}. */
    private static final long SMALL_SLOT = 4L << 20;
    private static final long CHUNK = 64L << 20;
    /** The least a new block of {@link #arenas} holds, where the budget leaves that much. */
    private static final long ARENA = 256L << 20;
    private static final long STAGING_CHUNK = 16L << 20;
    private static final int MAX_IN_FLIGHT = 3;
    /** Commands per submitted batch at most: 128 halved decode's submits for 2-6% (RX 9070 XT, 7B). */
    private static final int SUBMIT_EVERY = Integer.getInteger("brainiac.vulkan.submitEvery", 128);
    /** {@code -Dbrainiac.vulkan.validate=true} turns on the Khronos validation layer. */
    private static final boolean VALIDATE = Boolean.getBoolean("brainiac.vulkan.validate");
    /** Below this many recorded commands, an idle queue still waits for more before a submit. */
    private static final int SUBMIT_IDLE = Integer.getInteger("brainiac.vulkan.submitIdle", 16);

    /** A block of memory bound to one buffer; host-visible blocks are mapped at {@link #mapped}. */
    static final class Block {
        long memory;
        long buffer;
        long address;
        long size;
        long used;
        long mapped;
        /** The memory type it was allocated from. */
        int type;
        /** Whether it holds device data spilled to slower memory. */
        boolean spill;
    }

    /** A part of a block, owned by one storage at a time. */
    record Slot(Block block, long offset, long bytes, long address) {
    }

    final VkInstance instance;
    final VkPhysicalDevice physical;
    final VkDevice device;
    final VkQueue queue;
    final String deviceName;
    /** Device and driver, as a file name: what a tuning is kept for. */
    final String deviceKey;
    /** Whether the device is the CPU (lavapipe, SwiftShader): not tuned. */
    final boolean softwareDevice;
    final String deviceList;
    final long deviceMemory;
    final long budget;
    /**
     * Whether {@link #budget} was set ({@code -Dbrainiac.vulkan.memory}, in MB) and so caps
     * device-local memory, the rest spilling; otherwise it only says when to reclaim first.
     * When other programs fill the device, AMD's Windows driver refuses even system memory, so
     * a cap set below what they leave free is the way to spill early enough.
     */
    final boolean capped;
    final int maxGroups;
    /** Maximum workgroup shared memory in bytes reported by the device. */
    final int maxSharedMemory;
    /** Whether compute shaders support subgroup shuffle operations. */
    final boolean subgroupShuffle;
    /** Whether shaders can use doubles (float64 tensors). */
    final boolean fp64;
    /** Whether storage buffers can hold 16-bit values (float16 tensors). */
    final boolean storage16;
    /** Whether shaders have 16-bit integers (with {@link #storage16}: bfloat16 tensors). */
    final boolean int16;
    /**
     * Whether float16 products run on cooperative matrices (VK_KHR_cooperative_matrix, 16 x 16
     * x 16 float16 with float32 sums); {@code -Dbrainiac.vulkan.coopmat=false} turns their use off.
     */
    final boolean coopMatrix;
    /**
     * Whether 16 x 16 x 16 8-bit integer cooperative matrices with 32-bit sums run too (with
     * shaderInt8), for packed products over many rows; only with {@code -Dbrainiac.vulkan.coopInt8=true}:
     * on a 9070 XT their per-group scaling made prompts 39% slower than float16 matrices.
     */
    final boolean coopInt8;
    /**
     * Whether packed 8-bit integer dot products run (VK_KHR_shader_integer_dot_product), where
     * the device says they are accelerated, for products of a few rows with 2-bit levels; only
     * with {@code -Dbrainiac.vulkan.integerDot=true} ({@code =force}: where they are only
     * supported): on a 9070 XT the products were 5-13% faster, but quantizing the rows for each
     * product took more than that.
     */
    final boolean integerDot;
    private long debugMessenger;
    private final int family;
    private final long commandPool;
    private final long pipelineLayout;
    private final int deviceLocalType;
    private final int uploadType;
    private final int readbackType;
    /**
     * Host-visible memory for bulk uploads: system memory, not the small window of device memory
     * the CPU can map (256 MB on many integrated GPUs), as large as the host heap allows.
     */
    private final int bulkType;
    /**
     * Where device memory spills when the device-local heap is full: a host-visible type in
     * another heap (system memory on integrated GPUs and with resizable BAR), or -1.
     * {@code -Dbrainiac.vulkan.spill=false} turns spilling off.
     */
    private final int spillType;
    /**
     * Every host-visible type outside the device-local heap, {@link #spillType} first: when one
     * runs out (AMD's Windows driver refused type 1 after 948 MB of 45 GB), the next is tried.
     */
    private final int[] spillTypes;
    /** The device-local heap. */
    private final int deviceHeap;
    /** Whether the driver reports what this process may still allocate (VK_EXT_memory_budget). */
    private final boolean memoryBudget;
    /**
     * Device memory left free by the driver's budget: on an RX 9070 XT under Windows, filling
     * the device up to its last megabytes made even allocations of system memory fail.
     * {@code -Dbrainiac.vulkan.headroomMb}, default 256.
     */
    private static final long HEADROOM = Long.getLong("brainiac.vulkan.headroomMb", 256) << 20;
    /** Bytes spilled to {@link #spillTypes}. */
    private long spilled;
    /** Tests: device-local allocations fail once this many bytes are allocated (0: never). */
    long simulatedLimit;

    private final Map<String, Long> pipelines = new HashMap<>();
    private final java.util.TreeMap<Long, ArrayDeque<Slot>> free = new java.util.TreeMap<>();
    private final ConcurrentLinkedQueue<Slot> released = new ConcurrentLinkedQueue<>();
    /** The device-local blocks the slots above {@link #SMALL_SLOT} are cut from. */
    private final Arenas<Block> arenas = new Arenas<>();
    /** Ranges of released slots that commands since the last barrier still use. */
    private final Arenas.Used recycled = new Arenas.Used();
    /** As {@link #arenas}, for blocks that spilled to slower memory. */
    private final Arenas<Block> spillArenas = new Arenas<>();
    /** Every block allocated and not yet destroyed, for {@link #shutdown}. */
    private final java.util.Set<Block> live = java.util.Collections.newSetFromMap(new java.util.IdentityHashMap<>());
    /** Every batch made, for {@link #shutdown}. */
    private final List<Batch> batches = new ArrayList<>();
    /** The blocks small slots are cut from, the current {@link #chunk} last. */
    private final List<Block> chunks = new ArrayList<>();
    private Block chunk;
    private long allocated;
    /** Live Vulkan memory allocations, for out-of-memory messages (drivers limit their number). */
    private int allocations;
    private long inUse;
    private long peakInUse;

    private final ArrayDeque<Block> stagingPool = new ArrayDeque<>();
    private Block staging;
    /** Bulk upload blocks: each serves one batch, like staging, and returns when it is done. */
    private final ArrayDeque<Block> bulkPool = new ArrayDeque<>();
    private Block bulk;
    private static final long BULK_CHUNK = 32L << 20;
    /**
     * Staging blocks of {@link #stagingBlock} up to {@link #STAGED_CHUNK}, returned when their
     * copies are done: one allocation per matrix cost seconds of vkAllocateMemory under the
     * lock while a cache of experts filled (measured).
     */
    private final ArrayDeque<Block> stagedPool = new ArrayDeque<>();
    private static final long STAGED_CHUNK = 4L << 20;
    private Block readback;
    /** Small readback blocks for {@link #downloadLater}, each held by one pending copy. */
    private final ArrayDeque<Block> readbackPool = new ArrayDeque<>();
    static final long SMALL_READBACK = 64L << 10;

    private final ArrayDeque<Batch> idleBatches = new ArrayDeque<>();
    private final ArrayDeque<Batch> inFlight = new ArrayDeque<>();
    private Batch current;
    private final AddressSet written = new AddressSet();
    private final AddressSet read = new AddressSet();
    private final ByteBuffer push = ByteBuffer.allocateDirect(PUSH_BYTES).order(ByteOrder.nativeOrder());
    private final ByteBuffer inline = MemoryUtil.memAlloc(65536);

    long dispatches;
    long barriers;
    long submits;
    long waits;
    /** Full waits for the device ({@link #finish}), and their callers with {@code -Dbrainiac.vulkan.traceFinish=true}. */
    long finishes;
    static final boolean TRACE_FINISH = Boolean.getBoolean("brainiac.vulkan.traceFinish");
    final java.util.Map<String, Long> finishCallers = new java.util.HashMap<>();
    /** Nanoseconds spent waiting for the device, allocating device memory, creating pipelines, writing uploads. */
    long waitNanos, allocNanos, pipelineNanos, uploadNanos;
    /** Bytes uploaded from the host. */
    long uploaded;
    long reclaims;
    /** Pooled blocks given back without collecting garbage, once the device was full. */
    long fullReclaims;
    long collections;
    private long createdSinceCollect;

    /** Commands recorded together, submitted with one fence. */
    private static final class Batch {
        VkCommandBuffer commands;
        long fence;
        int count;
        final List<Runnable> done = new ArrayList<>();
        /** With {@link #PROFILE}: timestamps around each dispatch, and the shaders they time. */
        long queries;
        final List<String> timed = new ArrayList<>();
    }

    /**
     * {@code -Dbrainiac.vulkan.profile=true}: every dispatch runs alone (a barrier before it)
     * between two timestamps, and the device time per shader is counted. Slower, as nothing
     * overlaps, but shows which shaders the time goes to.
     */
    static final boolean PROFILE = "true".equals(System.getProperty("brainiac.vulkan.profile"))
            || "shapes".equals(System.getProperty("brainiac.vulkan.profile"));
    /** {@code -Dbrainiac.vulkan.profile=shapes}: times are kept per shader and work-group grid. */
    private static final boolean PROFILE_SHAPES = "shapes".equals(System.getProperty("brainiac.vulkan.profile"));
    /** Nanoseconds per timestamp tick. */
    private float timestampPeriod = 1;
    /** Device nanoseconds per shader, with {@link #PROFILE}. */
    final Map<String, Long> shaderNanos = new HashMap<>();
    /** With {@link #PROFILE}: device nanoseconds from each batch's start to its end, summed. */
    long batchNanos;
    /** With {@link #PROFILE}: the device's first batch start and last batch end, in ticks. */
    long firstTick = -1;
    long lastTick;

    /** Device nanoseconds from the first batch's start to the last one's end, with {@link #PROFILE}. */
    long spanNanos() {
        return firstTick < 0 ? 0 : (long) ((lastTick - firstTick) * (double) timestampPeriod);
    }

    /** Timed dispatches per key of {@link #shaderNanos}. */
    final Map<String, Long> shaderCalls = new HashMap<>();

    /**
     * Waits for the device and destroys it and the instance, at exit: NVIDIA's Linux driver
     * crashed in libEGL_nvidia while the JVM unloaded libraries under a live device.
     */
    void shutdown() {
        destroyDevice();
        destroyInstance();
    }

    /**
     * At exit, first part: waits for the device, then frees everything made on it (memory,
     * buffers, pipelines, fences, query pools, the command pool) before destroying it, as
     * Vulkan asks; drivers that keep threads of their own (NVIDIA's) crashed tearing down a
     * device that still held them.
     */
    void destroyDevice() {
        vkDeviceWaitIdle(device);
        for (Block b : List.copyOf(live)) {
            destroy(b);
        }
        for (Batch b : batches) {
            vkDestroyFence(device, b.fence, null);
            if (b.queries != 0) {
                vkDestroyQueryPool(device, b.queries, null);
            }
        }
        batches.clear();
        idleBatches.clear();
        inFlight.clear();
        current = null;
        for (Long p : pipelines.values()) {
            if (p != null && p != 0) {
                vkDestroyPipeline(device, p, null);
            }
        }
        pipelines.clear();
        vkDestroyPipelineLayout(device, pipelineLayout, null);
        vkDestroyCommandPool(device, commandPool, null);   // frees its command buffers
        vkDestroyDevice(device, null);
        MemoryUtil.memFree(inline);
    }

    /** At exit, last part: after every context's {@link #destroyDevice}. */
    void destroyInstance() {
        if (debugMessenger != 0) {
            EXTDebugUtils.vkDestroyDebugUtilsMessengerEXT(instance, debugMessenger, null);
            debugMessenger = 0;
        }
        vkDestroyInstance(instance, null);
    }

    VkContext() {
        try (MemoryStack st = stackPush()) {
            VkApplicationInfo app = VkApplicationInfo.calloc(st).sType$Default()
                    .pApplicationName(st.UTF8("brainiac")).pEngineName(st.UTF8("brainiac"))
                    .apiVersion(VK_API_VERSION_1_2);
            VkInstanceCreateInfo ici = VkInstanceCreateInfo.calloc(st).sType$Default().pApplicationInfo(app);
            if (VALIDATE) {
                // needs the Khronos validation layer (Vulkan SDK); messages go to standard error
                ici.ppEnabledLayerNames(st.pointers(st.UTF8("VK_LAYER_KHRONOS_validation")))
                        .ppEnabledExtensionNames(st.pointers(st.UTF8(EXTDebugUtils.VK_EXT_DEBUG_UTILS_EXTENSION_NAME)));
            }
            PointerBuffer pp = st.mallocPointer(1);
            check(vkCreateInstance(ici, null, pp), "vkCreateInstance");
            instance = new VkInstance(pp.get(0), ici);
            if (VALIDATE) {
                VkDebugUtilsMessengerCreateInfoEXT mci = VkDebugUtilsMessengerCreateInfoEXT.calloc(st).sType$Default()
                        .messageSeverity(EXTDebugUtils.VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT
                                | EXTDebugUtils.VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT)
                        .messageType(EXTDebugUtils.VK_DEBUG_UTILS_MESSAGE_TYPE_GENERAL_BIT_EXT
                                | EXTDebugUtils.VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT
                                | EXTDebugUtils.VK_DEBUG_UTILS_MESSAGE_TYPE_PERFORMANCE_BIT_EXT)
                        .pfnUserCallback((severity, types, data, user) -> {
                            System.err.println("[vulkan] " + VkDebugUtilsMessengerCallbackDataEXT.create(data)
                                    .pMessageString());
                            return VK_FALSE;
                        });
                LongBuffer lp = st.mallocLong(1);
                check(EXTDebugUtils.vkCreateDebugUtilsMessengerEXT(instance, mci, null, lp),
                        "vkCreateDebugUtilsMessengerEXT");
                debugMessenger = lp.get(0);
            }
        }
        try {
            Candidate chosen = choose();
            physical = chosen.device;
            try (MemoryStack ts = stackPush()) {
                VkPhysicalDeviceVulkan11Properties p11 = VkPhysicalDeviceVulkan11Properties.calloc(ts).sType$Default();
                VkPhysicalDeviceProperties2 p2 = VkPhysicalDeviceProperties2.calloc(ts).sType$Default()
                        .pNext(p11.address());
                vkGetPhysicalDeviceProperties2(physical, p2);
                VkPhysicalDeviceProperties tp = p2.properties();
                timestampPeriod = tp.limits().timestampPeriod();
                maxSharedMemory = tp.limits().maxComputeSharedMemorySize();
                subgroupShuffle = (p11.subgroupSupportedStages() & VK_SHADER_STAGE_COMPUTE_BIT) != 0
                        && (p11.subgroupSupportedOperations() & VK_SUBGROUP_FEATURE_SHUFFLE_BIT) != 0;
                deviceKey = (tp.deviceNameString() + "-" + Integer.toHexString(tp.vendorID()) + "-"
                        + Integer.toHexString(tp.deviceID()) + "-driver-" + Integer.toUnsignedString(tp.driverVersion()))
                        .replaceAll("[^A-Za-z0-9._-]+", "_");
                softwareDevice = tp.deviceType() == VK_PHYSICAL_DEVICE_TYPE_CPU;
            }
            deviceName = chosen.name;
            deviceList = candidatesText;
            family = chosen.family;
            maxGroups = chosen.maxGroups;
            fp64 = chosen.fp64;
            storage16 = chosen.storage16;
            int16 = chosen.int16;
            coopMatrix = chosen.coopMatrix;
            coopInt8 = coopMatrix && coopMatrixInt8(physical)
                    && Boolean.getBoolean("brainiac.vulkan.coopInt8");
            String dotSwitch = System.getProperty("brainiac.vulkan.integerDot", "");
            integerDot = ("true".equals(dotSwitch) || "force".equals(dotSwitch))
                    && integerDot(physical, "force".equals(dotSwitch));
            try (MemoryStack st = stackPush()) {
                // chained by address: LWJGL's typed pNext setters insert a struct in front of
                // the existing chain and would drop the links made before
                VkPhysicalDeviceSubgroupSizeControlFeaturesEXT sizes = VkPhysicalDeviceSubgroupSizeControlFeaturesEXT
                        .calloc(st).sType$Default().subgroupSizeControl(true).computeFullSubgroups(true);
                VkPhysicalDeviceCooperativeMatrixFeaturesKHR coop = VkPhysicalDeviceCooperativeMatrixFeaturesKHR
                        .calloc(st).sType$Default().cooperativeMatrix(true).pNext(sizes.address());
                VkPhysicalDeviceShaderIntegerDotProductFeaturesKHR dot = VkPhysicalDeviceShaderIntegerDotProductFeaturesKHR
                        .calloc(st).sType$Default().shaderIntegerDotProduct(true).pNext(coopMatrix ? coop.address() : 0);
                VkPhysicalDeviceVulkan12Features f12 = VkPhysicalDeviceVulkan12Features.calloc(st).sType$Default()
                        .bufferDeviceAddress(true).vulkanMemoryModel(coopMatrix)
                        .vulkanMemoryModelDeviceScope(coopMatrix).shaderFloat16(coopMatrix).shaderInt8(coopInt8)
                        .pNext(integerDot ? dot.address() : coopMatrix ? coop.address() : 0);
                VkPhysicalDeviceVulkan11Features f11 = VkPhysicalDeviceVulkan11Features.calloc(st).sType$Default()
                        .pNext(f12.address()).storageBuffer16BitAccess(storage16);
                VkPhysicalDeviceFeatures2 f2 = VkPhysicalDeviceFeatures2.calloc(st).sType$Default()
                        .pNext(f11.address());
                f2.features().shaderInt64(true).shaderFloat64(fp64).shaderInt16(int16);
                VkDeviceQueueCreateInfo.Buffer q = VkDeviceQueueCreateInfo.calloc(1, st).sType$Default()
                        .queueFamilyIndex(family).pQueuePriorities(st.floats(1f));
                // by address: LWJGL's typed pNext setters insert the struct in front of the
                // existing chain, which would drop f2's link to f12
                VkDeviceCreateInfo dci = VkDeviceCreateInfo.calloc(st).sType$Default().pNext(f2.address())
                        .pQueueCreateInfos(q);
                List<java.nio.ByteBuffer> extensions = new ArrayList<>();
                if (coopMatrix) {
                    extensions.add(st.UTF8(KHRCooperativeMatrix.VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME));
                    extensions.add(st.UTF8(EXTSubgroupSizeControl.VK_EXT_SUBGROUP_SIZE_CONTROL_EXTENSION_NAME));
                }
                if (integerDot) {
                    extensions.add(st.UTF8(KHRShaderIntegerDotProduct.VK_KHR_SHADER_INTEGER_DOT_PRODUCT_EXTENSION_NAME));
                }
                if (!extensions.isEmpty()) {
                    PointerBuffer names = st.mallocPointer(extensions.size());
                    for (java.nio.ByteBuffer e : extensions) {
                        names.put(e);
                    }
                    dci.ppEnabledExtensionNames(names.flip());
                }
                PointerBuffer pp = st.mallocPointer(1);
                check(vkCreateDevice(physical, dci, null, pp), "vkCreateDevice");
                device = new VkDevice(pp.get(0), physical, dci, VK_API_VERSION_1_2);
                vkGetDeviceQueue(device, family, 0, pp);
                queue = new VkQueue(pp.get(0), device);

                VkCommandPoolCreateInfo pci = VkCommandPoolCreateInfo.calloc(st).sType$Default()
                        .flags(VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT).queueFamilyIndex(family);
                LongBuffer lp = st.mallocLong(1);
                check(vkCreateCommandPool(device, pci, null, lp), "vkCreateCommandPool");
                commandPool = lp.get(0);

                VkPushConstantRange.Buffer range = VkPushConstantRange.calloc(1, st)
                        .stageFlags(VK_SHADER_STAGE_COMPUTE_BIT).offset(0).size(PUSH_BYTES);
                VkPipelineLayoutCreateInfo lci = VkPipelineLayoutCreateInfo.calloc(st).sType$Default()
                        .pPushConstantRanges(range);
                check(vkCreatePipelineLayout(device, lci, null, lp), "vkCreatePipelineLayout");
                pipelineLayout = lp.get(0);

                VkPhysicalDeviceMemoryProperties mp = VkPhysicalDeviceMemoryProperties.calloc(st);
                vkGetPhysicalDeviceMemoryProperties(physical, mp);
                deviceLocalType = memoryType(mp, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0);
                uploadType = memoryType(mp, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
                int cached = memoryType(mp, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT
                        | VK_MEMORY_PROPERTY_HOST_CACHED_BIT, 0);
                readbackType = cached >= 0 ? cached : uploadType;
                int bulk = bulkType(mp);
                bulkType = bulk >= 0 ? bulk : uploadType;
                if (deviceLocalType < 0 || uploadType < 0) {
                    throw new IllegalStateException("no suitable memory types");
                }
                deviceMemory = mp.memoryHeaps(mp.memoryTypes(deviceLocalType).heapIndex()).size();
                spillType = "false".equals(System.getProperty("brainiac.vulkan.spill")) ? -1
                        : spillType(mp, mp.memoryTypes(deviceLocalType).heapIndex());
                spillTypes = spillType < 0 ? new int[0] : spillTypes(mp, mp.memoryTypes(deviceLocalType).heapIndex(), spillType);
                deviceHeap = mp.memoryTypes(deviceLocalType).heapIndex();
                memoryBudget = hasExtension(physical, EXTMemoryBudget.VK_EXT_MEMORY_BUDGET_EXTENSION_NAME);
                Integer mb = Integer.getInteger("brainiac.vulkan.memory");
                budget = mb != null ? (long) mb << 20 : deviceMemory / 10 * 8;
                capped = mb != null;
            }
        } catch (RuntimeException | Error e) {
            vkDestroyInstance(instance, null);
            throw e;
        }
    }

    // ------------------------------------------------------------------ device choice

    private record Candidate(VkPhysicalDevice device, String name, int type, int family, int maxGroups,
            boolean fp64, boolean storage16, boolean int16, boolean coopMatrix, String problem) {
    }

    private String candidatesText = "";

    private Candidate choose() {
        String types = System.getProperty("brainiac.vulkan.devices", "gpu").toLowerCase(Locale.ROOT);
        List<Candidate> all = new ArrayList<>();
        try (MemoryStack st = stackPush()) {
            IntBuffer ip = st.mallocInt(1);
            check(vkEnumeratePhysicalDevices(instance, ip, null), "vkEnumeratePhysicalDevices");
            PointerBuffer handles = st.mallocPointer(ip.get(0));
            check(vkEnumeratePhysicalDevices(instance, ip, handles), "vkEnumeratePhysicalDevices");
            for (int i = 0; i < handles.capacity(); i++) {
                all.add(describe(new VkPhysicalDevice(handles.get(i), instance)));
            }
        }
        StringBuilder text = new StringBuilder();
        List<Candidate> usable = new ArrayList<>();
        for (int i = 0; i < all.size(); i++) {
            Candidate c = all.get(i);
            String problem = c.problem;
            if (problem == null && c.type == VK_PHYSICAL_DEVICE_TYPE_CPU && types.equals("gpu")) {
                problem = "a CPU device; set -Dbrainiac.vulkan.devices=all to use it";
            }
            text.append(i == 0 ? "" : ", ").append(i).append(": ").append(c.name)
                    .append(problem == null ? "" : " (" + problem + ")");
            if (problem == null) {
                usable.add(c);
            }
        }
        candidatesText = text.toString();
        Integer index = Integer.getInteger("brainiac.vulkan.device");
        if (index != null) {
            if (index < 0 || index >= all.size() || all.get(index).problem != null) {
                throw new IllegalStateException("brainiac.vulkan.device=" + index + " is not usable; devices: "
                        + candidatesText);
            }
            return all.get(index);
        }
        if (usable.isEmpty()) {
            throw new IllegalStateException("no usable Vulkan device; devices: "
                    + (all.isEmpty() ? "none" : candidatesText));
        }
        usable.sort(Comparator.comparingInt(c -> switch (c.type) {
            case VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU -> 0;
            case VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU -> 1;
            case VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU -> 2;
            case VK_PHYSICAL_DEVICE_TYPE_CPU -> 4;
            default -> 3;
        }));
        return usable.get(0);
    }

    private static Candidate describe(VkPhysicalDevice pd) {
        try (MemoryStack st = stackPush()) {
            VkPhysicalDeviceProperties props = VkPhysicalDeviceProperties.calloc(st);
            vkGetPhysicalDeviceProperties(pd, props);
            String name = props.deviceNameString();
            // unsigned: AMD reports 2^32 - 1 here, which as an int would be -1
            int maxGroups = (int) Math.min(Integer.toUnsignedLong(props.limits().maxComputeWorkGroupCount(0)), 65535);
            String problem = null;
            boolean fp64 = false;
            boolean storage16 = false;
            boolean int16 = false;
            boolean coopMatrix = false;
            if (VK_API_VERSION_MAJOR(props.apiVersion()) == 1 && VK_API_VERSION_MINOR(props.apiVersion()) < 2) {
                problem = "needs Vulkan 1.2";
            } else if (props.limits().maxPushConstantsSize() < PUSH_BYTES) {
                problem = "push constants too small";
            } else {
                VkPhysicalDeviceVulkan12Features f12 = VkPhysicalDeviceVulkan12Features.calloc(st).sType$Default();
                VkPhysicalDeviceVulkan11Features f11 = VkPhysicalDeviceVulkan11Features.calloc(st).sType$Default()
                        .pNext(f12.address());
                VkPhysicalDeviceFeatures2 f2 = VkPhysicalDeviceFeatures2.calloc(st).sType$Default()
                        .pNext(f11.address());
                vkGetPhysicalDeviceFeatures2(pd, f2);
                fp64 = f2.features().shaderFloat64();
                int16 = f2.features().shaderInt16();
                storage16 = f11.storageBuffer16BitAccess();
                coopMatrix = storage16 && f12.vulkanMemoryModel() && f12.vulkanMemoryModelDeviceScope()
                        && f12.shaderFloat16() && cooperativeMatrix(pd);
                if (!f12.bufferDeviceAddress()) {
                    problem = "no buffer device address";
                } else if (!f2.features().shaderInt64()) {
                    problem = "no 64-bit integers in shaders";
                }
            }
            int family = -1;
            IntBuffer ip = st.mallocInt(1);
            vkGetPhysicalDeviceQueueFamilyProperties(pd, ip, null);
            VkQueueFamilyProperties.Buffer families = VkQueueFamilyProperties.calloc(ip.get(0), st);
            vkGetPhysicalDeviceQueueFamilyProperties(pd, ip, families);
            for (int f = 0; f < families.capacity() && family < 0; f++) {
                if ((families.get(f).queueFlags() & VK_QUEUE_COMPUTE_BIT) != 0) {
                    family = f;
                }
            }
            if (family < 0 && problem == null) {
                problem = "no compute queue";
            }
            return new Candidate(pd, name, props.deviceType(), family, maxGroups, fp64, storage16, int16, coopMatrix,
                    problem);
        }
    }

    private static boolean hasExtension(VkPhysicalDevice pd, String name) {
        return extensions(pd).contains(name);
    }

    /**
     * The names of a device's extensions. The list goes on the heap: NVIDIA's drivers report
     * about 250 extensions of 260 bytes each, more than LWJGL's 64 KB thread stack holds.
     */
    private static java.util.Set<String> extensions(VkPhysicalDevice pd) {
        try (MemoryStack st = stackPush()) {
            IntBuffer ip = st.mallocInt(1);
            vkEnumerateDeviceExtensionProperties(pd, (java.nio.ByteBuffer) null, ip, null);
            VkExtensionProperties.Buffer exts = VkExtensionProperties.calloc(ip.get(0));
            try {
                vkEnumerateDeviceExtensionProperties(pd, (java.nio.ByteBuffer) null, ip, exts);
                java.util.Set<String> names = new java.util.HashSet<>();
                for (int i = 0; i < ip.get(0); i++) {
                    names.add(exts.get(i).extensionNameString());
                }
                return names;
            } finally {
                exts.free();
            }
        }
    }

    /**
     * The driver's room ({@link #deviceRoom}) at the first allocation, or -1 before it. Under
     * Windows the budget can grow past what is free when other programs hold device memory
     * (an RX 9070 XT with 6.5 GB free let a 14B model allocate 11 GB, paged by the system,
     * until even spilling failed), so this process takes at most what was free when it began.
     */
    private long startRoom = -1;

    /** @return device-heap bytes this process may still allocate: the budget's room, at most what was free at the start */
    private long room() {
        long now = deviceRoom();
        if (startRoom < 0) {
            startRoom = now;
        }
        return startRoom == Long.MAX_VALUE ? now : Math.min(now, startRoom - allocated);
    }

    /** @return each memory heap's size, flags, and the budget and this process's usage the driver reports, for errors */
    private String heaps() {
        try (MemoryStack st = stackPush()) {
            VkPhysicalDeviceMemoryBudgetPropertiesEXT b = VkPhysicalDeviceMemoryBudgetPropertiesEXT.calloc(st).sType$Default();
            VkPhysicalDeviceMemoryProperties2 p = VkPhysicalDeviceMemoryProperties2.calloc(st).sType$Default();
            if (memoryBudget) {
                p.pNext(b.address());
            }
            vkGetPhysicalDeviceMemoryProperties2(physical, p);
            VkPhysicalDeviceMemoryProperties mp = p.memoryProperties();
            StringBuilder out = new StringBuilder();
            for (int h = 0; h < mp.memoryHeapCount(); h++) {
                out.append(h == 0 ? "" : ", ").append("heap ").append(h).append(' ')
                        .append(mp.memoryHeaps(h).size() >> 20).append(" MB flags ").append(mp.memoryHeaps(h).flags());
                if (memoryBudget) {
                    out.append(" budget ").append(b.heapBudget(h) >> 20).append(" MB usage ")
                            .append(b.heapUsage(h) >> 20).append(" MB");
                }
            }
            out.append("; types");
            for (int t = 0; t < mp.memoryTypeCount(); t++) {
                out.append(' ').append(t).append(":heap ").append(mp.memoryTypes(t).heapIndex()).append("/flags ")
                        .append(mp.memoryTypes(t).propertyFlags());
            }
            return out.toString();
        }
    }

    /** @return device-heap bytes this process may still allocate by the driver's budget; MAX_VALUE if unknown */
    private long deviceRoom() {
        if (!memoryBudget) {
            return Long.MAX_VALUE;
        }
        try (MemoryStack st = stackPush()) {
            VkPhysicalDeviceMemoryBudgetPropertiesEXT b = VkPhysicalDeviceMemoryBudgetPropertiesEXT.calloc(st).sType$Default();
            VkPhysicalDeviceMemoryProperties2 p = VkPhysicalDeviceMemoryProperties2.calloc(st).sType$Default();
            p.pNext(b.address());
            vkGetPhysicalDeviceMemoryProperties2(physical, p);
            long budget = b.heapBudget(deviceHeap);
            return budget == 0 ? Long.MAX_VALUE : budget - b.heapUsage(deviceHeap);
        }
    }

    /** Whether a device has 16 x 16 x 16 float16 cooperative matrices with float32 sums in subgroups. */
    private static boolean cooperativeMatrix(VkPhysicalDevice pd) {
        try (MemoryStack st = stackPush()) {
            IntBuffer ip = st.mallocInt(1);
            java.util.Set<String> names = extensions(pd);
            boolean has = names.contains(KHRCooperativeMatrix.VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME);
            boolean sizes = names.contains(EXTSubgroupSizeControl.VK_EXT_SUBGROUP_SIZE_CONTROL_EXTENSION_NAME);
            if (!has || !sizes || pd.getCapabilities().vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR == 0) {
                return false;
            }
            // the shader needs whole subgroups of 32: 8 per work group of 256
            VkPhysicalDeviceSubgroupSizeControlFeaturesEXT sf = VkPhysicalDeviceSubgroupSizeControlFeaturesEXT.calloc(st)
                    .sType$Default();
            vkGetPhysicalDeviceFeatures2(pd, VkPhysicalDeviceFeatures2.calloc(st).sType$Default().pNext(sf.address()));
            VkPhysicalDeviceSubgroupSizeControlPropertiesEXT sp = VkPhysicalDeviceSubgroupSizeControlPropertiesEXT
                    .calloc(st).sType$Default();
            vkGetPhysicalDeviceProperties2(pd, VkPhysicalDeviceProperties2.calloc(st).sType$Default()
                    .pNext(sp.address()));
            if (!sf.subgroupSizeControl() || !sf.computeFullSubgroups() || sp.minSubgroupSize() > 32
                    || sp.maxSubgroupSize() < 32 || (sp.requiredSubgroupSizeStages() & VK_SHADER_STAGE_COMPUTE_BIT) == 0
                    || Integer.toUnsignedLong(sp.maxComputeWorkgroupSubgroups()) < 8) {
                return false;
            }
            KHRCooperativeMatrix.vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR(pd, ip, null);
            VkCooperativeMatrixPropertiesKHR.Buffer props = VkCooperativeMatrixPropertiesKHR.calloc(ip.get(0), st);
            for (int i = 0; i < props.capacity(); i++) {
                props.get(i).sType$Default();
            }
            KHRCooperativeMatrix.vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR(pd, ip, props);
            for (VkCooperativeMatrixPropertiesKHR c : props) {
                if (c.MSize() == 16 && c.NSize() == 16 && c.KSize() == 16
                        && c.AType() == KHRCooperativeMatrix.VK_COMPONENT_TYPE_FLOAT16_KHR
                        && c.BType() == KHRCooperativeMatrix.VK_COMPONENT_TYPE_FLOAT16_KHR
                        && c.CType() == KHRCooperativeMatrix.VK_COMPONENT_TYPE_FLOAT32_KHR
                        && c.ResultType() == KHRCooperativeMatrix.VK_COMPONENT_TYPE_FLOAT32_KHR
                        && c.scope() == KHRCooperativeMatrix.VK_SCOPE_SUBGROUP_KHR) {
                    return true;
                }
            }
            return false;
        }
    }

    /** Whether a device has packed 4 x 8-bit signed integer dot products, accelerated unless {@code supported} suffices. */
    private static boolean integerDot(VkPhysicalDevice pd, boolean supported) {
        if (!hasExtension(pd, KHRShaderIntegerDotProduct.VK_KHR_SHADER_INTEGER_DOT_PRODUCT_EXTENSION_NAME)) {
            return false;
        }
        try (MemoryStack st = stackPush()) {
            VkPhysicalDeviceShaderIntegerDotProductFeaturesKHR f = VkPhysicalDeviceShaderIntegerDotProductFeaturesKHR
                    .calloc(st).sType$Default();
            vkGetPhysicalDeviceFeatures2(pd, VkPhysicalDeviceFeatures2.calloc(st).sType$Default().pNext(f.address()));
            VkPhysicalDeviceShaderIntegerDotProductPropertiesKHR props = VkPhysicalDeviceShaderIntegerDotProductPropertiesKHR
                    .calloc(st).sType$Default();
            vkGetPhysicalDeviceProperties2(pd, VkPhysicalDeviceProperties2.calloc(st).sType$Default()
                    .pNext(props.address()));
            return f.shaderIntegerDotProduct() && (supported || props.integerDotProduct4x8BitPackedSignedAccelerated());
        }
    }

    /** Whether a device has 16 x 16 x 16 signed 8-bit cooperative matrices with 32-bit sums in subgroups, and shaderInt8. */
    private static boolean coopMatrixInt8(VkPhysicalDevice pd) {
        try (MemoryStack st = stackPush()) {
            VkPhysicalDeviceVulkan12Features f12 = VkPhysicalDeviceVulkan12Features.calloc(st).sType$Default();
            vkGetPhysicalDeviceFeatures2(pd, VkPhysicalDeviceFeatures2.calloc(st).sType$Default().pNext(f12.address()));
            if (!f12.shaderInt8()) {
                return false;
            }
            IntBuffer ip = st.mallocInt(1);
            KHRCooperativeMatrix.vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR(pd, ip, null);
            VkCooperativeMatrixPropertiesKHR.Buffer props = VkCooperativeMatrixPropertiesKHR.calloc(ip.get(0), st);
            for (int i = 0; i < props.capacity(); i++) {
                props.get(i).sType$Default();
            }
            KHRCooperativeMatrix.vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR(pd, ip, props);
            for (VkCooperativeMatrixPropertiesKHR c : props) {
                if (c.MSize() == 16 && c.NSize() == 16 && c.KSize() == 16
                        && c.AType() == KHRCooperativeMatrix.VK_COMPONENT_TYPE_SINT8_KHR
                        && c.BType() == KHRCooperativeMatrix.VK_COMPONENT_TYPE_SINT8_KHR
                        && c.CType() == KHRCooperativeMatrix.VK_COMPONENT_TYPE_SINT32_KHR
                        && c.ResultType() == KHRCooperativeMatrix.VK_COMPONENT_TYPE_SINT32_KHR
                        && !c.saturatingAccumulation() && c.scope() == KHRCooperativeMatrix.VK_SCOPE_SUBGROUP_KHR) {
                    return true;
                }
            }
            return false;
        }
    }

    /** A host-visible, coherent memory type that is not device-local, on the largest heap; or -1. */
    private static int bulkType(VkPhysicalDeviceMemoryProperties mp) {
        int best = -1;
        int need = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        for (int i = 0; i < mp.memoryTypeCount(); i++) {
            int flags = mp.memoryTypes(i).propertyFlags();
            if ((flags & need) == need && (flags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) == 0
                    && (best < 0 || mp.memoryHeaps(mp.memoryTypes(i).heapIndex()).size()
                            > mp.memoryHeaps(mp.memoryTypes(best).heapIndex()).size())) {
                best = i;
            }
        }
        return best;
    }

    /** A host-visible memory type outside the device-local heap, preferring the largest heap. */
    private static int spillType(VkPhysicalDeviceMemoryProperties mp, int deviceHeap) {
        int best = -1;
        for (int i = 0; i < mp.memoryTypeCount(); i++) {
            int flags = mp.memoryTypes(i).propertyFlags();
            int heap = mp.memoryTypes(i).heapIndex();
            if (heap != deviceHeap && (flags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) != 0
                    && (best < 0 || mp.memoryHeaps(heap).size() > mp.memoryHeaps(mp.memoryTypes(best).heapIndex()).size())) {
                best = i;
            }
        }
        return best;
    }

    /** {@code first}, then the other host-visible types outside the device heap, in order. */
    private static int[] spillTypes(VkPhysicalDeviceMemoryProperties mp, int deviceHeap, int first) {
        List<Integer> types = new ArrayList<>(List.of(first));
        for (int i = 0; i < mp.memoryTypeCount(); i++) {
            int flags = mp.memoryTypes(i).propertyFlags();
            // not AMD's device-coherent, uncached types (0x40, 0x80): slow, and refused for these buffers
            if (i != first && mp.memoryTypes(i).heapIndex() != deviceHeap
                    && (flags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) != 0 && (flags & 0xc0) == 0) {
                types.add(i);
            }
        }
        return types.stream().mapToInt(Integer::intValue).toArray();
    }

    private static int memoryType(VkPhysicalDeviceMemoryProperties mp, int required, int preferred) {
        int fallback = -1;
        for (int i = 0; i < mp.memoryTypeCount(); i++) {
            int flags = mp.memoryTypes(i).propertyFlags();
            if ((flags & required) == required) {
                if ((flags & preferred) == preferred) {
                    return i;
                }
                if (fallback < 0) {
                    fallback = i;
                }
            }
        }
        return fallback;
    }

    // ------------------------------------------------------------------ memory

    static long bucket(long bytes) {
        long b = Math.max(256, bytes);
        long step = Long.highestOneBit(b) >> 3;
        return (b + step - 1) / step * step;
    }

    /** A device-local slot of at least {@code bytes}. Contents are undefined. */
    Slot allocate(long bytes) {
        long size = bucket(bytes);
        drainReleased();
        Slot s;
        if (size > SMALL_SLOT) {
            s = large(size);
        } else {
            ArrayDeque<Slot> list = free.get(size);
            s = list == null ? null : list.poll();
            if (s == null) {
                if (allocated + CHUNK > budget && allocated > 0 && !deviceFull() && collectDue()) {
                    reclaim();
                    list = free.get(size);
                    s = list == null ? null : list.poll();
                }
                if (s == null) {
                    s = create(size);
                }
            }
        }
        inUse += s.bytes;
        peakInUse = Math.max(peakInUse, inUse);
        return s;
    }

    /**
     * The least time between garbage collections the pool asks for, {@code
     * -Dbrainiac.vulkan.collectEvery} in milliseconds: at the device's limit nearly every
     * allocation would otherwise collect, and models that release their tensors gain little.
     */
    private static final long COLLECT_EVERY = Long.getLong("brainiac.vulkan.collectEvery", 1000) * 1_000_000L;
    private long lastCollect = System.nanoTime() - COLLECT_EVERY;

    private boolean collectDue() {
        return System.nanoTime() - lastCollect >= COLLECT_EVERY;
    }

    /** A slot above {@link #SMALL_SLOT}. */
    private Slot large(long size) {
        Slot s = taken(arenas, size);
        if (s != null) {
            return s;
        }
        boolean over = allocated + size > budget && allocated > 0;
        if (over && !deviceFull() && collectDue()) {
            reclaim();
            s = taken(arenas, size);
        } else if (over && arenas.unused() > 0) {
            // give back the unused blocks a new one would go past the budget or spill past,
            // and only as many as it needs: the others stay for what comes next
            finish();
            fullReclaims++;
            arenas.removeUnused(Math.max(size, ARENA)).forEach(this::destroy);
        }
        if (s == null && over) {
            // a spilled model reuses its spilled blocks without draining the device each time
            s = taken(spillArenas, size);
        }
        if (s != null) {
            return s;
        }
        collectBeforeNew(size);
        s = taken(arenas, size);
        if (s != null) {
            return s;
        }
        // a whole arena where it fits, else just what is asked, which may spill
        boolean whole = allocated + ARENA <= budget && room() >= ARENA + HEADROOM;
        long bytes = whole ? Math.max(ARENA, size) : size;
        Block b = block(bytes, deviceLocalType, false);
        Arenas<Block> into = b.spill ? spillArenas : arenas;
        into.add(b, bytes);
        return taken(into, size);
    }

    private Slot taken(Arenas<Block> from, long size) {
        Arenas.Range<Block> r = from.take(size);
        if (r == null) {
            return null;
        }
        long address = r.block().address + r.offset();
        if (recycled.overlaps(address, size)) {
            barrier();
        }
        return new Slot(r.block(), r.offset(), size, address);
    }

    /**
     * Asks for a garbage collection before the pool grows much: slots return to it only once the
     * JVM collects their tensors, which can take long when little Java memory is allocated
     * (inference queues many batches and releases nothing).
     */
    private void collectBeforeNew(long size) {
        createdSinceCollect += size;
        if (inUse > budget / 2 && createdSinceCollect > Math.min(256L << 20, budget / 16) && collectDue()) {
            createdSinceCollect = 0;
            collections++;
            lastCollect = System.nanoTime();
            System.gc();
            drainReleased();
        }
    }

    /** A new slot of at most {@link #SMALL_SLOT}, at the end of the current chunk. */
    private Slot create(long size) {
        collectBeforeNew(size);
        ArrayDeque<Slot> list = free.get(size);
        Slot pooled = list == null ? null : list.poll();
        if (pooled != null) {
            return pooled;
        }
        if (chunk == null || chunk.used + size > chunk.size) {
            chunk = block(CHUNK, deviceLocalType, false);
            chunks.add(chunk);
        }
        Slot s = new Slot(chunk, chunk.used, size, chunk.address + chunk.used);
        chunk.used += size;
        return s;
    }

    /** Called from any thread, such as the cleaner's. */
    void free(Slot slot) {
        released.add(slot);
    }

    private void drainReleased() {
        Slot s;
        while ((s = released.poll()) != null) {
            inUse -= s.bytes;
            fresh.add(s);
        }
    }

    /**
     * Slots released since the last command was recorded, kept out of the pool until the next one
     * is: the operation being recorded may already hold one, taken from a tensor the garbage
     * collector freed after its slot or address was read (Java ends a local's life at its last
     * use). Handed out again, it would alias that operation's inputs; given back to the device by
     * {@link #reclaim}, the command would use a destroyed buffer and the device would be lost.
     */
    private final List<Slot> fresh = new ArrayList<>();

    private void pool() {
        for (Slot s : fresh) {
            if (s.bytes > SMALL_SLOT) {
                if (written.contains(s.address) || read.contains(s.address)) {
                    recycled.add(s.address, s.bytes);
                }
                (s.block.spill ? spillArenas : arenas).give(s.block, s.offset, s.bytes);
            } else {
                free.computeIfAbsent(s.bytes, k -> new ArrayDeque<>()).add(s);
            }
        }
        fresh.clear();
    }

    /**
     * Frees unused arenas, and chunks all of whose slots are unused, after
     * collecting garbage, to stay within the budget. Freeing chunks matters when one model is
     * closed and another loaded: its small tensors' slots have sizes the next model may never
     * ask for again.
     */
    void reclaim() {
        reclaim(false);
    }

    /** @param between whether no operation is being recorded, so slots just released may go too */
    void reclaim(boolean between) {
        reclaims++;
        finish();
        lastCollect = System.nanoTime();
        System.gc();
        try {
            Thread.sleep(20);
        } catch (InterruptedException e) {
            Thread.currentThread().interrupt();
        }
        drainReleased();
        if (between) {
            pool();
        }
        arenas.removeUnused(Long.MAX_VALUE).forEach(this::destroy);
        if (between) {
            // spilled blocks stay otherwise: a spilled model reuses them
            spillArenas.removeUnused(Long.MAX_VALUE).forEach(this::destroy);
        }
        reclaimChunks();
    }

    private void reclaimChunks() {
        Map<Block, long[]> unused = new java.util.IdentityHashMap<>();
        for (Block c : chunks) {
            if (c != chunk) {
                unused.put(c, new long[1]);
            }
        }
        if (unused.isEmpty()) {
            return;
        }
        for (ArrayDeque<Slot> list : free.values()) {
            for (Slot s : list) {
                long[] bytes = unused.get(s.block());
                if (bytes != null) {
                    bytes[0] += s.bytes();
                }
            }
        }
        java.util.Set<Block> empty = java.util.Collections.newSetFromMap(new java.util.IdentityHashMap<>());
        unused.forEach((c, bytes) -> {
            if (bytes[0] == c.used) {
                empty.add(c);
            }
        });
        if (empty.isEmpty()) {
            return;
        }
        for (var it = free.values().iterator(); it.hasNext(); ) {
            ArrayDeque<Slot> list = it.next();
            list.removeIf(s -> empty.contains(s.block()));
            if (list.isEmpty()) {
                it.remove();
            }
        }
        for (Block c : empty) {
            destroy(c);
        }
        chunks.removeIf(empty::contains);
    }

    private Block block(long size, int type, boolean map) {
        try {
            return tryBlock(size, type, map, false);
        } catch (OutOfDeviceMemory e) {
            if (type != deviceLocalType) {
                throw e;
            }
            try {
                if (deviceFull()) {
                    throw e;   // reclaimed when it filled up: spill without waiting again
                }
                reclaim();
                return tryBlock(size, type, map, false);
            } catch (OutOfDeviceMemory again) {
                fullAt = allocated;
                // the device's own memory is full: slower memory the device reads over the bus
                if (spillType < 0) {
                    if (simulatedLimit > 0) {
                        return tryBlock(size, uploadType, map, true);
                    }
                    throw again;
                }
                OutOfDeviceMemory last = again;
                StringBuilder tried = new StringBuilder();
                for (int i = spillFrom; i < spillTypes.length; i++) {
                    try {
                        Block b = tryBlock(size, spillTypes[i], map, true);
                        spillFrom = i;   // the types before it are full: start here next time
                        return b;
                    } catch (OutOfDeviceMemory full) {
                        tried.append(tried.isEmpty() ? "" : "; ").append(full.getMessage());
                        if (last == again || full.getMessage().startsWith("out of")) {
                            last = full;   // a type that ran out says more than one these buffers cannot use
                        }
                    }
                }
                throw new OutOfDeviceMemory(last.getMessage() + " (other programs may fill the device: close them, or"
                        + " cap this one's device memory below what they leave with -Dbrainiac.vulkan.memory=MB, the"
                        + " rest spilling to system memory); device-local: " + again.getMessage()
                        + "; spill types tried: " + tried + "; heaps: " + heaps());
            }
        }
    }

    /**
     * The device-local bytes allocated when an allocation last failed even after reclaiming;
     * while no more than that is allocated again, new blocks spill without reclaiming first.
     */
    private long fullAt = -1;
    /** The first of {@link #spillTypes} that still had room. */
    private int spillFrom;

    /**
     * Frees every unused pooled block now, and lets device-local allocation be tried again
     * even if the device filled up before: for after much memory was released.
     */
    void trim() {
        reclaim(true);
        destroyIdleHostPool(stagingPool);
        destroyIdleHostPool(bulkPool);
        destroyIdleHostPool(stagedPool);
        destroyIdleHostPool(readbackPool);
        if (readback != null) {
            destroy(readback);
            readback = null;
        }
        fullAt = -1;
    }

    private void destroyIdleHostPool(ArrayDeque<Block> pool) {
        Block b;
        while ((b = pool.poll()) != null) {
            destroy(b);
        }
    }

    private boolean deviceFull() {
        if (fullAt >= 0 && allocated < fullAt) {
            fullAt = -1;   // blocks were freed since
        }
        return fullAt >= 0 && spillType >= 0;
    }

    /** @return bytes spilled from device-local memory to slower memory */
    long spilled() {
        return spilled;
    }

    private static final class OutOfDeviceMemory extends IllegalStateException {
        private static final long serialVersionUID = 1L;

        OutOfDeviceMemory(String message) {
            super(message);
        }
    }

    private Block tryBlock(long size, int type, boolean map, boolean spill) {
        try (MemoryStack st = stackPush()) {
            Block b = new Block();
            b.size = size;
            b.type = type;
            b.spill = spill;
            if (!spill && type == deviceLocalType && simulatedLimit > 0 && allocated + size > simulatedLimit) {
                throw new OutOfDeviceMemory("simulated: out of device memory");
            }
            if (!spill && type == deviceLocalType && spillType >= 0 && capped && allocated + size > budget) {
                throw new OutOfDeviceMemory("device memory cap of " + (budget >> 20) + " MB reached allocating "
                        + (size >> 20) + " MB");
            }
            if (!spill && type == deviceLocalType && spillType >= 0 && room() < size + HEADROOM) {
                throw new OutOfDeviceMemory("device memory budget reached allocating " + (size >> 20) + " MB ("
                        + (allocated >> 20) + " MB allocated, " + (room() >> 20) + " MB room)");
            }
            VkBufferCreateInfo bci = VkBufferCreateInfo.calloc(st).sType$Default().size(size)
                    .usage(VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT
                            | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT)
                    .sharingMode(VK_SHARING_MODE_EXCLUSIVE);
            LongBuffer lp = st.mallocLong(1);
            check(vkCreateBuffer(device, bci, null, lp), "vkCreateBuffer");
            b.buffer = lp.get(0);
            VkMemoryRequirements req = VkMemoryRequirements.calloc(st);
            vkGetBufferMemoryRequirements(device, b.buffer, req);
            if ((req.memoryTypeBits() & (1 << type)) == 0) {
                vkDestroyBuffer(device, b.buffer, null);
                if (spill) {
                    // not one for these buffers (AMD's device-coherent types): the next is tried
                    throw new OutOfDeviceMemory("memory type " + type + " cannot hold storage buffers");
                }
                throw new IllegalStateException("memory type " + type + " cannot hold storage buffers");
            }
            VkMemoryAllocateFlagsInfo flags = VkMemoryAllocateFlagsInfo.calloc(st).sType$Default()
                    .flags(VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT);
            VkMemoryAllocateInfo mai = VkMemoryAllocateInfo.calloc(st).sType$Default().pNext(flags)
                    .allocationSize(req.size()).memoryTypeIndex(type);
            long t = System.nanoTime();
            int r = vkAllocateMemory(device, mai, null, lp);
            allocNanos += System.nanoTime() - t;
            if (r != VK_SUCCESS) {
                vkDestroyBuffer(device, b.buffer, null);
                if (r == VK_ERROR_OUT_OF_DEVICE_MEMORY || r == VK_ERROR_OUT_OF_HOST_MEMORY) {
                    throw new OutOfDeviceMemory("out of Vulkan memory allocating " + (size >> 20) + " MB ("
                            + (allocated >> 20) + " MB allocated, " + (spilled >> 20) + " MB spilled; memory type "
                            + type + (spill ? ", spilling" : "") + ", result " + r + ", " + allocations + " allocations, "
                            + (deviceRoom() == Long.MAX_VALUE ? "no budget" : (deviceRoom() >> 20) + " MB left by the budget, "
                            + (startRoom >> 20) + " MB at the start") + ")");
                }
                check(r, "vkAllocateMemory");
            }
            b.memory = lp.get(0);
            allocations++;
            live.add(b);
            check(vkBindBufferMemory(device, b.buffer, b.memory, 0), "vkBindBufferMemory");
            b.address = vkGetBufferDeviceAddress(device,
                    VkBufferDeviceAddressInfo.calloc(st).sType$Default().buffer(b.buffer));
            if (map) {
                PointerBuffer pp = st.mallocPointer(1);
                check(vkMapMemory(device, b.memory, 0, VK_WHOLE_SIZE, 0, pp), "vkMapMemory");
                b.mapped = pp.get(0);
            }
            if (spill) {
                spilled += size;
            } else if (type == deviceLocalType) {
                allocated += size;
            }
            return b;
        }
    }

    private void destroy(Block b) {
        live.remove(b);
        if (b.mapped != 0) {
            vkUnmapMemory(device, b.memory);
        }
        vkDestroyBuffer(device, b.buffer, null);
        vkFreeMemory(device, b.memory, null);
        allocations--;
        if (b.spill) {
            spilled -= b.size;
            spillFrom = 0;
        } else if (b.type == deviceLocalType) {
            allocated -= b.size;
        }
    }

    long allocated() {
        return allocated;
    }

    long peakInUse() {
        return peakInUse;
    }

    /** @return bytes in use, after counting slots released since the last allocation */
    long inUse() {
        drainReleased();
        return inUse;
    }

    void resetPeak() {
        drainReleased();
        peakInUse = inUse;
    }

    // ------------------------------------------------------------------ pipelines

    private long pipeline(String name) {
        Long p = pipelines.get(name);
        if (p != null) {
            return p;
        }
        byte[] code;
        try (InputStream in = VkContext.class.getResourceAsStream("shaders/" + name + ".spv")) {
            if (in == null) {
                throw new IllegalStateException("missing shader " + name);
            }
            code = in.readAllBytes();
        } catch (IOException e) {
            throw new UncheckedIOException(e);
        }
        long p2 = createPipeline(code, name.startsWith("matmul_coop") || name.startsWith("attention_coop"));
        pipelines.put(name, p2);
        return p2;
    }

    /** Whether a pipeline is known by this name, precompiled or {@link #register registered}. */
    boolean hasPipeline(String name) {
        return pipelines.containsKey(name);
    }

    /** Makes SPIR-V compiled at run time (a fused shader) available to {@link #dispatch} by name. */
    void register(String name, byte[] code) {
        pipelines.put(name, createPipeline(code, false));
    }

    /** @param subgroups32 whether the shader needs whole subgroups of 32 invocations */
    private long createPipeline(byte[] code, boolean subgroups32) {
        long t = System.nanoTime();
        try {
            return createPipelineTimed(code, subgroups32);
        } finally {
            pipelineNanos += System.nanoTime() - t;
        }
    }

    private long createPipelineTimed(byte[] code, boolean subgroups32) {
        ByteBuffer spirv = MemoryUtil.memAlloc(code.length);
        try (MemoryStack st = stackPush()) {
            spirv.put(code).flip();
            LongBuffer lp = st.mallocLong(1);
            check(vkCreateShaderModule(device, VkShaderModuleCreateInfo.calloc(st).sType$Default().pCode(spirv),
                    null, lp), "vkCreateShaderModule");
            long module = lp.get(0);
            VkPipelineShaderStageCreateInfo stage = VkPipelineShaderStageCreateInfo.calloc(st).sType$Default()
                    .stage(VK_SHADER_STAGE_COMPUTE_BIT).module(module).pName(st.UTF8("main"));
            if (subgroups32) {
                VkPipelineShaderStageRequiredSubgroupSizeCreateInfoEXT size =
                        VkPipelineShaderStageRequiredSubgroupSizeCreateInfoEXT.calloc(st).sType$Default()
                                .requiredSubgroupSize(32);
                stage.flags(EXTSubgroupSizeControl.VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT_EXT)
                        .pNext(size.address());
            }
            VkComputePipelineCreateInfo.Buffer ci = VkComputePipelineCreateInfo.calloc(1, st).sType$Default()
                    .stage(stage).layout(pipelineLayout);
            check(vkCreateComputePipelines(device, VK_NULL_HANDLE, ci, null, lp), "vkCreateComputePipelines");
            vkDestroyShaderModule(device, module, null);
            return lp.get(0);
        } finally {
            MemoryUtil.memFree(spirv);
        }
    }

    // ------------------------------------------------------------------ recording

    /** The push constant buffer to fill for the next {@link #dispatch}; cleared. */
    ByteBuffer push() {
        push.clear();
        return push;
    }

    private Batch recording() {
        if (current == null) {
            Batch b = idleBatches.poll();
            try (MemoryStack st = stackPush()) {
                if (b == null) {
                    b = new Batch();
                    batches.add(b);
                    VkCommandBufferAllocateInfo ai = VkCommandBufferAllocateInfo.calloc(st).sType$Default()
                            .commandPool(commandPool).level(VK_COMMAND_BUFFER_LEVEL_PRIMARY).commandBufferCount(1);
                    PointerBuffer pp = st.mallocPointer(1);
                    check(vkAllocateCommandBuffers(device, ai, pp), "vkAllocateCommandBuffers");
                    b.commands = new VkCommandBuffer(pp.get(0), device);
                    LongBuffer lp = st.mallocLong(1);
                    check(vkCreateFence(device, VkFenceCreateInfo.calloc(st).sType$Default(), null, lp),
                            "vkCreateFence");
                    b.fence = lp.get(0);
                    if (PROFILE) {
                        check(vkCreateQueryPool(device, VkQueryPoolCreateInfo.calloc(st).sType$Default()
                                .queryType(VK_QUERY_TYPE_TIMESTAMP).queryCount(2 * SUBMIT_EVERY + 2), null, lp),
                                "vkCreateQueryPool");
                        b.queries = lp.get(0);
                    }
                }
                check(vkBeginCommandBuffer(b.commands, VkCommandBufferBeginInfo.calloc(st).sType$Default()
                        .flags(VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT)), "vkBeginCommandBuffer");
                if (PROFILE) {
                    vkCmdResetQueryPool(b.commands, b.queries, 0, 2 * SUBMIT_EVERY + 2);
                    // the batch's own start and end, for the time the device spent on batches at all
                    vkCmdWriteTimestamp(b.commands, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, b.queries, 2 * SUBMIT_EVERY);
                }
            }
            current = b;
        }
        return current;
    }

    /** Inserts a barrier first if this access conflicts with an earlier one since the last barrier. */
    private void access(long write, long... reads) {
        boolean hazard = write != 0 && (written.contains(write) || read.contains(write));
        for (int i = 0; i < reads.length && !hazard; i++) {
            hazard = written.contains(reads[i]);
        }
        if (hazard) {
            barrier();
        }
        if (write != 0) {
            written.add(write);
        }
        for (long r : reads) {
            read.add(r);
        }
    }

    void barrier() {
        try (MemoryStack st = stackPush()) {
            VkMemoryBarrier.Buffer mb = VkMemoryBarrier.calloc(1, st).sType$Default()
                    .srcAccessMask(VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT)
                    .dstAccessMask(VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT
                            | VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT);
            int stages = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT;
            vkCmdPipelineBarrier(recording().commands, stages, stages, 0, mb, null, null);
        }
        written.clear();
        read.clear();
        recycled.clear();
        barriers++;
    }

    /**
     * Records a compute dispatch of {@code groups} work groups with the push constants in
     * {@link #push()}. {@code write} and {@code reads} are the slots touched (their base addresses).
     */
    void dispatch(String shader, long groups, Slot write, Slot... reads) {
        dispatch(shader, groups, 1, write, reads);
    }

    void dispatch(String shader, long groups, int groupsZ, Slot write, Slot... reads) {
        if (groups == 0 || groupsZ == 0) {
            return;
        }
        long x = Math.min(groups, maxGroups);
        long y = (groups + x - 1) / x;
        dispatch(shader, (int) x, (int) y, groupsZ, write, reads);
    }

    void dispatch(String shader, int x, int y, int z, Slot write, Slot... reads) {
        dispatchCore(shader, x, y, z, write, null, reads);
    }

    /** A dispatch that writes several slots. */
    void dispatch(String shader, long groups, Slot[] writes, Slot... reads) {
        if (groups == 0) {
            return;
        }
        long x = Math.min(groups, maxGroups);
        dispatch(shader, (int) x, (int) ((groups + x - 1) / x), 1, writes, reads);
    }

    /** Dispatches per shader, for {@link VulkanBackend#statistics()}. */
    final java.util.Map<String, Long> perShader = new java.util.HashMap<>();

    void dispatch(String shader, int x, int y, int z, Slot[] writes, Slot... reads) {
        dispatchCore(shader, x, y, z, null, writes, reads);
    }

    private void dispatchCore(String shader, int x, int y, int z, Slot singleWrite, Slot[] writes, Slot[] reads) {
        if (x == 0 || y == 0 || z == 0) {
            return;
        }
        perShader.merge(shader, 1L, Long::sum);
        long p = pipeline(shader);
        boolean timed = PROFILE && recording().timed.size() < SUBMIT_EVERY;
        if (timed) {
            // alone: the first timestamp waits for everything before it. Before the hazard
            // tracking, which a barrier clears: this dispatch's own accesses must stay recorded
            barrier();
        }
        boolean hazard = false;
        if (singleWrite != null) {
            long a = singleWrite.address;
            hazard = a != 0 && (written.contains(a) || read.contains(a));
        } else if (writes != null) {
            for (int i = 0; i < writes.length && !hazard; i++) {
                long a = writes[i].address;
                hazard = a != 0 && (written.contains(a) || read.contains(a));
            }
        }
        if (reads != null) {
            for (int i = 0; i < reads.length && !hazard; i++) {
                long a = reads[i].address;
                hazard = a != 0 && written.contains(a);
            }
        }
        if (hazard) {
            barrier();
        }
        if (singleWrite != null) {
            if (singleWrite.address != 0) {
                written.add(singleWrite.address);
            }
        } else if (writes != null) {
            for (Slot s : writes) {
                if (s.address != 0) {
                    written.add(s.address);
                }
            }
        }
        if (reads != null) {
            for (Slot s : reads) {
                if (s.address != 0) {
                    read.add(s.address);
                }
            }
        }
        Batch b = recording();
        if (timed) {
            vkCmdWriteTimestamp(b.commands, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, b.queries, 2 * b.timed.size());
        }
        vkCmdBindPipeline(b.commands, VK_PIPELINE_BIND_POINT_COMPUTE, p);
        push.flip();
        vkCmdPushConstants(b.commands, pipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, push);
        vkCmdDispatch(b.commands, x, y, z);
        if (timed) {
            vkCmdWriteTimestamp(b.commands, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, b.queries, 2 * b.timed.size() + 1);
            b.timed.add(PROFILE_SHAPES ? shader + "[" + x + "x" + y + "x" + z + "]" : shader);
        }
        dispatches++;
        recorded(b);
    }

    /** Sets {@code bytes} bytes at {@code offset} of a slot to a 32-bit pattern. */
    void fill(Slot s, long offset, long bytes, int pattern) {
        if (bytes == 0) {
            return;
        }
        access(s.address);
        Batch b = recording();
        vkCmdFillBuffer(b.commands, s.block.buffer, s.offset + offset, bytes, pattern);
        recorded(b);
    }

    /** Copies bytes between slots. */
    void copy(Slot from, long fromOffset, Slot to, long toOffset, long bytes) {
        if (bytes == 0) {
            return;
        }
        access(to.address, from.address);
        Batch b = recording();
        try (MemoryStack st = stackPush()) {
            vkCmdCopyBuffer(b.commands, from.block.buffer, to.block.buffer, VkBufferCopy.calloc(1, st)
                    .srcOffset(from.offset + fromOffset).dstOffset(to.offset + toOffset).size(bytes));
        }
        recorded(b);
    }

    /**
     * Writes host data into a slot: small amounts inline in the command buffer, larger ones
     * through a staging buffer. {@code writer} fills a direct buffer of {@code bytes} bytes.
     */
    void upload(Slot s, long bytes, java.util.function.Consumer<ByteBuffer> writer) {
        if (bytes == 0) {
            return;
        }
        long t = System.nanoTime();
        uploaded += bytes;
        access(s.address);
        Batch b = recording();
        if (bytes <= inline.capacity()) {
            // whole 32-bit words, as vkCmdUpdateBuffer requires; the padding stays inside the slot
            int words = (int) ((bytes + 3) & ~3L);
            inline.clear().limit(words);
            inline.putInt(words - 4, 0);
            writer.accept(inline);
            inline.position(0).limit(words);
            vkCmdUpdateBuffer(b.commands, s.block.buffer, s.offset, inline);
        } else {
            Block from;
            long at;
            if (bytes > STAGING_CHUNK / 2) {
                from = block(bytes, bulkType, true);
                at = 0;
                b.done.add(() -> destroy(from));
            } else {
                at = stage(b, bytes);
                from = staging;
            }
            writer.accept(MemoryUtil.memByteBuffer(from.mapped + at, Math.toIntExact(bytes)).order(ByteOrder.nativeOrder()));
            try (MemoryStack st = stackPush()) {
                vkCmdCopyBuffer(b.commands, from.buffer, s.block.buffer,
                        VkBufferCopy.calloc(1, st).srcOffset(at).dstOffset(s.offset).size(bytes));
            }
        }
        uploadNanos += System.nanoTime() - t;
        recorded(b);
    }

    /**
     * Copies host memory into a slot. Large amounts stream through blocks of system memory,
     * each submitted once full, so the device copies one while the next is written.
     */
    void upload(Slot s, MemorySegment src) {
        long bytes = src.byteSize();
        if (bytes <= STAGING_CHUNK / 2) {
            upload(s, bytes, b -> MemorySegment.ofBuffer(b).copyFrom(src));
            return;
        }
        long t = System.nanoTime();
        uploaded += bytes;
        access(s.address);
        long done = 0;
        while (done < bytes) {
            Batch b = recording();
            if (bulk == null || bulk.used == bulk.size) {
                Block fresh = bulkPool.poll();
                bulk = fresh != null ? fresh : block(BULK_CHUNK, bulkType, true);
                bulk.used = 0;
                Block mine = bulk;
                b.done.add(() -> bulkPool.add(mine));
            }
            long n = Math.min(bytes - done, bulk.size - bulk.used);
            MemorySegment.ofBuffer(MemoryUtil.memByteBuffer(bulk.mapped + bulk.used, (int) n)).copyFrom(src.asSlice(done, n));
            try (MemoryStack st = stackPush()) {
                vkCmdCopyBuffer(b.commands, bulk.buffer, s.block.buffer, VkBufferCopy.calloc(1, st)
                        .srcOffset(bulk.used).dstOffset(s.offset + done).size(n));
            }
            bulk.used += n;
            done += n;
            recorded(b);
            if (bulk != null && bulk.used == bulk.size) {
                submit();   // the device copies this block while the next one is written
            }
        }
        uploadNanos += System.nanoTime() - t;
    }

    /**
     * A mapped block of system memory for {@link #uploadStaged}: the caller fills it without the
     * backend's lock, so that a background upload's copy does not hold up the thread computing.
     */
    Block stagingBlock(long bytes) {
        if (bytes <= STAGED_CHUNK) {
            Block pooled = stagedPool.poll();
            return pooled != null ? pooled : block(STAGED_CHUNK, bulkType, true);
        }
        return block(bytes, bulkType, true);
    }

    /** Returns an unused staging block to the pool or destroys it when its upload was cancelled. */
    void recycleStagingBlock(Block from) {
        if (from == null) {
            return;
        }
        if (from.size == STAGED_CHUNK) {
            stagedPool.add(from);
        } else {
            destroy(from);
        }
    }

    /** Copies {@code src} into a mapped staging block at {@code offset}, supporting blocks larger than 2 GiB. */
    static void copyToMapped(Block b, long offset, MemorySegment src) {
        long len = src.byteSize();
        long step = 1L << 30;
        for (long done = 0; done < len; done += step) {
            int n = (int) Math.min(step, len - done);
            MemorySegment.ofBuffer(MemoryUtil.memByteBuffer(b.mapped + offset + done, n))
                    .copyFrom(src.asSlice(done, n));
        }
    }

    /**
     * Copies parts of a filled staging block to slots: part {@code i} is {@code bytes[i]} bytes
     * at {@code at[i]}. The block is pooled or freed once the copies are done.
     */
    void uploadStaged(Block from, Slot[] to, long[] at, long[] bytes) {
        uploadStaged(from, to, at, bytes, new long[to.length]);
    }

    /** As {@link #uploadStaged(Block, Slot[], long[], long[])}, part {@code i} into its slot at {@code into[i]}. */
    void uploadStaged(Block from, Slot[] to, long[] at, long[] bytes, long[] into) {
        if (to.length == 0) {
            recycleStagingBlock(from);
            return;
        }
        long t = System.nanoTime();
        Batch b = null;
        for (int i = 0; i < to.length; i++) {
            uploaded += bytes[i];
            access(to[i].address);
            b = recording();
            try (MemoryStack st = stackPush()) {
                vkCmdCopyBuffer(b.commands, from.buffer, to[i].block.buffer,
                        VkBufferCopy.calloc(1, st).srcOffset(at[i]).dstOffset(to[i].offset + into[i]).size(bytes[i]));
            }
            if (i < to.length - 1) {
                recorded(b);
            }
        }
        b.done.add(from.size == STAGED_CHUNK ? () -> stagedPool.add(from) : () -> destroy(from));
        uploadNanos += System.nanoTime() - t;
        recorded(b);
    }

    /** Room for {@code bytes} bytes in the staging chunk, for commands recorded into {@code b}. */
    private long stage(Batch b, long bytes) {
        if (staging == null || staging.used + bytes > staging.size) {
            // a staging chunk serves one batch (submit lets go of it) and returns when it is done
            Block fresh = stagingPool.poll();
            staging = fresh != null ? fresh : block(STAGING_CHUNK, uploadType, true);
            staging.used = 0;
            Block mine = staging;
            b.done.add(() -> stagingPool.add(mine));
        }
        long at = staging.used;
        staging.used += (bytes + 255) & ~255L;
        return at;
    }

    /**
     * Host data that commands recorded next read by device address, such as the pointers and
     * shapes of a fused shader: written into host-visible staging memory now (coherent, so
     * visible at submit) instead of copied by a command. {@code writer} fills {@code bytes} bytes.
     *
     * @return the device address of the data
     */
    long hostData(int bytes, java.util.function.Consumer<ByteBuffer> writer) {
        Batch b = recording();
        long at = stage(b, bytes);
        writer.accept(MemoryUtil.memByteBuffer(staging.mapped + at, bytes).order(ByteOrder.nativeOrder()));
        return staging.address + at;
    }

    /** Copies a slot's first {@code bytes} bytes to the host, waiting for all work before it. */
    ByteBuffer download(Slot s, long bytes) {
        if (readback == null || readback.size < bytes) {
            if (readback != null) {
                finish();
                destroy(readback);
            }
            readback = block(Math.max(bucket(bytes), 1L << 20), readbackType, true);
        }
        if (bytes > 0) {
            access(0, s.address);
            Batch b = recording();
            try (MemoryStack st = stackPush()) {
                vkCmdCopyBuffer(b.commands, s.block.buffer, readback.buffer,
                        VkBufferCopy.calloc(1, st).srcOffset(s.offset).dstOffset(0).size(bytes));
                VkMemoryBarrier.Buffer mb = VkMemoryBarrier.calloc(1, st).sType$Default()
                        .srcAccessMask(VK_ACCESS_TRANSFER_WRITE_BIT).dstAccessMask(VK_ACCESS_HOST_READ_BIT);
                vkCmdPipelineBarrier(b.commands, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, mb,
                        null, null);
            }
        }
        finish();
        return MemoryUtil.memByteBuffer(readback.mapped, Math.toIntExact(bytes)).order(ByteOrder.nativeOrder());
    }

    /** Copies a slot into {@code dst} in bounded chunks, supporting transfers larger than 2 GiB. */
    void download(Slot s, MemorySegment dst) {
        long bytes = dst.byteSize();
        if (bytes == 0) {
            finish();
            return;
        }
        long chunk = Math.min(bytes, BULK_CHUNK);
        if (readback == null || readback.size < chunk) {
            if (readback != null) {
                finish();
                destroy(readback);
            }
            readback = block(Math.max(bucket(chunk), 1L << 20), readbackType, true);
        }
        for (long done = 0; done < bytes; done += chunk) {
            int n = (int) Math.min(chunk, bytes - done);
            access(0, s.address);
            Batch b = recording();
            try (MemoryStack st = stackPush()) {
                vkCmdCopyBuffer(b.commands, s.block.buffer, readback.buffer,
                        VkBufferCopy.calloc(1, st).srcOffset(s.offset + done).dstOffset(0).size(n));
                VkMemoryBarrier.Buffer mb = VkMemoryBarrier.calloc(1, st).sType$Default()
                        .srcAccessMask(VK_ACCESS_TRANSFER_WRITE_BIT).dstAccessMask(VK_ACCESS_HOST_READ_BIT);
                vkCmdPipelineBarrier(b.commands, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, mb,
                        null, null);
            }
            finish();
            dst.asSlice(done, n).copyFrom(MemorySegment.ofBuffer(MemoryUtil.memByteBuffer(readback.mapped, n)));
        }
    }

    /** A copy to the host that is done once the batch it was submitted with is. */
    static final class Pending {
        Block block;
        long bytes;
        boolean done;
    }

    /**
     * Copies a slot's first {@code bytes} bytes (at most {@link #SMALL_READBACK}) to the host
     * without waiting: the recorded work is submitted, and {@link #read} waits for just that
     * batch, so the host can record more work meanwhile.
     */
    Pending downloadLater(Slot s, long bytes) {
        Pending p = new Pending();
        Block r = readbackPool.poll();
        p.block = r != null ? r : block(SMALL_READBACK, readbackType, true);
        p.bytes = bytes;
        if (bytes > 0) {
            access(0, s.address);
            Batch b = recording();
            try (MemoryStack st = stackPush()) {
                vkCmdCopyBuffer(b.commands, s.block.buffer, p.block.buffer,
                        VkBufferCopy.calloc(1, st).srcOffset(s.offset).dstOffset(0).size(bytes));
                VkMemoryBarrier.Buffer mb = VkMemoryBarrier.calloc(1, st).sType$Default()
                        .srcAccessMask(VK_ACCESS_TRANSFER_WRITE_BIT).dstAccessMask(VK_ACCESS_HOST_READ_BIT);
                vkCmdPipelineBarrier(b.commands, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, mb,
                        null, null);
            }
            b.count++;
            b.done.add(() -> p.done = true);
            submit();
        } else {
            p.done = true;
        }
        return p;
    }

    /** The values of a {@link #downloadLater}, waiting for the batch that copies them. */
    ByteBuffer read(Pending p) {
        if (!p.done) {
            submit();   // what was recorded since runs while the host waits
            while (!p.done) {
                if (inFlight.isEmpty()) {
                    throw new IllegalStateException("the copy to the host was never submitted");
                }
                complete(inFlight.poll());
            }
        }
        return MemoryUtil.memByteBuffer(p.block.mapped, (int) p.bytes).order(ByteOrder.nativeOrder());
    }

    /** Returns a {@link #downloadLater}'s block, once its values are read. */
    void release(Pending p) {
        if (p.block != null) {
            readbackPool.add(p.block);
            p.block = null;
        }
    }

    private void recorded(Batch b) {
        b.count++;
        if (!fresh.isEmpty()) {
            pool();
        }
        if (b.count >= SUBMIT_EVERY) {
            submit();
        } else if (b.count >= SUBMIT_IDLE) {
            retire();
            if (inFlight.isEmpty()) {
                submit();
            }
        }
    }

    /** Submits the recorded commands without waiting. */
    void submit() {
        Batch b = current;
        if (b == null) {
            return;
        }
        current = null;
        staging = null;   // its space belongs to this batch until it completes
        bulk = null;
        while (inFlight.size() >= MAX_IN_FLIGHT) {
            complete(inFlight.poll());
        }
        try (MemoryStack st = stackPush()) {
            if (PROFILE) {
                vkCmdWriteTimestamp(b.commands, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, b.queries, 2 * SUBMIT_EVERY + 1);
            }
            check(vkEndCommandBuffer(b.commands), "vkEndCommandBuffer");
            VkSubmitInfo si = VkSubmitInfo.calloc(st).sType$Default().pCommandBuffers(st.pointers(b.commands));
            check(vkQueueSubmit(queue, si, b.fence), "vkQueueSubmit");
        }
        submits++;
        inFlight.add(b);
    }

    /** Recycles batches the device has finished. */
    private void retire() {
        while (!inFlight.isEmpty() && vkGetFenceStatus(device, inFlight.peek().fence) == VK_SUCCESS) {
            complete(inFlight.poll());
        }
    }

    private void complete(Batch b) {
        try (MemoryStack st = stackPush()) {
            LongBuffer fence = st.longs(b.fence);
            if (vkGetFenceStatus(device, b.fence) != VK_SUCCESS) {
                waits++;
                long t = System.nanoTime();
                check(vkWaitForFences(device, fence, true, Long.MAX_VALUE), "vkWaitForFences");
                waitNanos += System.nanoTime() - t;
            }
            check(vkResetFences(device, fence), "vkResetFences");
        }
        if (PROFILE) {
            try (MemoryStack st = stackPush()) {
                LongBuffer ticks = st.mallocLong(2);
                check(vkGetQueryPoolResults(device, b.queries, 2 * SUBMIT_EVERY, 2, ticks, 8,
                        VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT), "vkGetQueryPoolResults");
                batchNanos += (long) ((ticks.get(1) - ticks.get(0)) * (double) timestampPeriod);
                firstTick = firstTick < 0 ? ticks.get(0) : Math.min(firstTick, ticks.get(0));
                lastTick = Math.max(lastTick, ticks.get(1));
            }
        }
        if (!b.timed.isEmpty()) {
            try (MemoryStack st = stackPush()) {
                LongBuffer ticks = st.mallocLong(2 * b.timed.size());
                check(vkGetQueryPoolResults(device, b.queries, 0, 2 * b.timed.size(), ticks, 8,
                        VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT), "vkGetQueryPoolResults");
                for (int i = 0; i < b.timed.size(); i++) {
                    long ns = (long) ((ticks.get(2 * i + 1) - ticks.get(2 * i)) * (double) timestampPeriod);
                    shaderNanos.merge(b.timed.get(i), Math.max(0, ns), Long::sum);
                    shaderCalls.merge(b.timed.get(i), 1L, Long::sum);
                }
            }
            b.timed.clear();
        }
        check(vkResetCommandBuffer(b.commands, 0), "vkResetCommandBuffer");
        for (Runnable r : b.done) {
            r.run();
        }
        b.done.clear();
        b.count = 0;
        idleBatches.add(b);
    }

    /** Submits everything recorded and waits until the device has run it. */
    void finish() {
        finishes++;
        if (TRACE_FINISH) {
            finishCallers.merge(caller(), 1L, Long::sum);
        }
        submit();
        while (!inFlight.isEmpty()) {
            complete(inFlight.poll());
        }
        written.clear();
        read.clear();
        recycled.clear();
    }

    /** The first frames outside the Vulkan backend and the tensor core: who asked to wait. */
    private static String caller() {
        return StackWalker.getInstance().walk(f -> f
                .filter(x -> !x.getClassName().startsWith("io.github.zzuegg.brainiac.backend.")
                        && !x.getClassName().startsWith("io.github.zzuegg.brainiac.tensor."))
                .limit(2).map(x -> x.getClassName().substring(x.getClassName().lastIndexOf('.') + 1) + "."
                        + x.getMethodName() + ":" + x.getLineNumber())
                .collect(java.util.stream.Collectors.joining(" < ")));
    }

    static void check(int result, String what) {
        if (result != VK_SUCCESS) {
            throw new IllegalStateException(what + " failed: VkResult " + result);
        }
    }
}

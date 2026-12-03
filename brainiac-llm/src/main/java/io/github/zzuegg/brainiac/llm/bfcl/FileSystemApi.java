package io.github.zzuegg.brainiac.llm.bfcl;

import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Objects;

/** BFCL's {@code GorillaFileSystem}: a file tree in memory, worked like a shell. */
final class FileSystemApi extends Api {

    /** A file: equal to another of the same name and content. */
    static final class File {
        String name;
        String content;

        File(String name, String content) {
            this.name = name;
            this.content = content;
        }

        @Override
        public boolean equals(Object o) {
            return o instanceof File f && Objects.equals(name, f.name) && Objects.equals(content, f.content);
        }

        @Override
        public int hashCode() {
            return Objects.hash(name, content);
        }

        @Override
        public String toString() {
            return "<<File: " + name + ", Content: " + content + ">>";
        }
    }

    /** A directory: equal to another of the same name and contents (not parent). */
    static final class Directory {
        String name;
        Directory parent;
        Map<String, Object> contents = new LinkedHashMap<>();

        Directory(String name, Directory parent) {
            this.name = name;
            this.parent = parent;
        }

        void addFile(String fileName, String content) {
            if (contents.containsKey(fileName)) {
                throw new Py.Error("File '" + fileName + "' already exists in directory '" + name + "'.");
            }
            contents.put(fileName, new File(fileName, content));
        }

        void addDirectory(String dirName) {
            if (contents.containsKey(dirName)) {
                throw new Py.Error("Directory '" + dirName + "' already exists in directory '" + name + "'.");
            }
            contents.put(dirName, new Directory(dirName, this));
        }

        Object item(String itemName) {
            return ".".equals(itemName) ? this : contents.get(itemName);
        }

        @Override
        public boolean equals(Object o) {
            return o instanceof Directory d && Objects.equals(name, d.name) && contents.equals(d.contents);
        }

        @Override
        public int hashCode() {
            return Objects.hash(name, contents.keySet());
        }

        @Override
        public String toString() {
            return "<Directory: " + name + ", Parent: " + (parent != null ? parent.name : "None") + ", Contents: "
                    + Py.repr(contents) + ">";
        }
    }

    private Directory root;
    private Directory current;
    private boolean longContext;

    FileSystemApi() {
        super("pwd()", "ls(a=False)", "cd(folder)", "mkdir(dir_name)", "touch(file_name)", "echo(content, file_name=None)",
                "cat(file_name)", "find(path='.', name=None)", "wc(file_name, mode='l')", "sort(file_name)",
                "grep(file_name, pattern)", "du(human_readable=False)", "tail(file_name, lines=10)",
                "diff(file_name1, file_name2)", "mv(source, destination)", "rm(file_name)", "rmdir(dir_name)",
                "cp(source, destination)");
    }

    @Override
    String name() {
        return "GorillaFileSystem";
    }

    @Override
    void load(Map<String, Object> scenario, boolean longContext) {
        this.longContext = longContext;
        root = new Directory("/", null);
        if (scenario.get("root") instanceof Map<?, ?> r && !r.isEmpty()) {
            Map.Entry<?, ?> first = r.entrySet().iterator().next();
            Directory top = new Directory(String.valueOf(first.getKey()), null);
            root = loadDirectory(contents(first.getValue()), top);
        }
        current = root;
    }

    private static Map<?, ?> contents(Object dirData) {
        return (Map<?, ?>) ((Map<?, ?>) dirData).get("contents");
    }

    private Directory loadDirectory(Map<?, ?> current, Directory parent) {
        boolean bottommost = true;
        for (Map.Entry<?, ?> e : current.entrySet()) {
            String name = String.valueOf(e.getKey());
            Map<?, ?> data = (Map<?, ?>) e.getValue();
            if ("directory".equals(data.get("type"))) {
                bottommost = false;
                Directory d = loadDirectory(contents(data), new Directory(name, parent));
                parent.contents.put(name, d);
            } else if ("file".equals(data.get("type"))) {
                String content = (String) data.get("content");
                if (longContext && !LongContext.list("FILES_TAIL_USED").contains(name)) {
                    content += LongContext.text("FILE_CONTENT_EXTENSION");
                }
                parent.contents.put(name, new File(name, content));
            }
        }
        if (bottommost && longContext) {
            for (Object n : LongContext.list("POPULATE_FILE_EXTENSION")) {
                parent.addFile(String.valueOf(n), "");
            }
        }
        return parent;
    }

    @Override
    Map<String, Object> state() {
        Map<String, Object> s = new LinkedHashMap<>();
        s.put("root", root);
        s.put("long_context", longContext);
        return s;
    }

    private static Map<String, Object> one(String key, Object value) {
        Map<String, Object> m = new LinkedHashMap<>();
        m.put(key, value);
        return m;
    }

    private static Map<String, Object> error(String message) {
        return one("error", message);
    }

    private static boolean valid(Object name) {
        if (!(name instanceof String s)) {
            throw Py.typeError("argument of type '" + Py.typeName(name) + "' is not iterable");
        }
        for (char c : "|/\\?%*:\"><".toCharArray()) {
            if (s.indexOf(c) >= 0) {
                return false;
            }
        }
        return true;
    }

    /** {@code name in self._current_dir.contents}. */
    private Object here(Object name) {
        return name instanceof String s ? current.contents.get(s) : null;
    }

    private boolean isHere(Object name) {
        return name instanceof String s && current.contents.containsKey(s);
    }

    @Override
    Object run(String method, Args a) {
        return switch (method) {
            case "pwd" -> {
                List<String> path = new ArrayList<>();
                for (Directory d = current; d != null; d = d.parent) {
                    path.add(d.name);
                }
                java.util.Collections.reverse(path);
                yield one("current_working_directory", "/" + String.join("/", path));
            }
            case "ls" -> {
                List<Object> names = new ArrayList<>();
                for (String n : current.contents.keySet()) {
                    if (Py.truthy(a.get("a")) || !n.startsWith(".")) {
                        names.add(n);
                    }
                }
                yield one("current_directory_content", names);
            }
            case "cd" -> cd(a.text("folder"));
            case "mkdir" -> {
                Object n = a.get("dir_name");
                if (!valid(n)) {
                    yield error("mkdir: cannot create directory '" + n + "': Invalid character");
                }
                if (isHere(n)) {
                    yield error("mkdir: cannot create directory '" + n + "': File exists");
                }
                current.addDirectory((String) n);
                yield null;
            }
            case "touch" -> {
                Object n = a.get("file_name");
                if (!valid(n)) {
                    yield error("touch: cannot touch '" + n + "': Invalid character");
                }
                if (isHere(n)) {
                    yield error("touch: cannot touch '" + n + "': File exists");
                }
                current.addFile((String) n, "");
                yield null;
            }
            case "echo" -> {
                Object content = a.get("content");
                Object n = a.get("file_name");
                if (n == null) {
                    yield one("terminal_output", content);
                }
                if (!valid(n)) {
                    yield error("echo: cannot write to '" + n + "': Invalid character");
                }
                if (Py.truthy(n)) {
                    if (isHere(n)) {
                        Object item = here(n);
                        if (!(item instanceof File f)) {
                            throw new Py.Error("'Directory' object has no attribute '_write'");
                        }
                        f.content = content instanceof String s ? s : Py.str(content);
                        yield null;
                    }
                    yield error("echo: cannot write to '" + n + "': No such file");
                }
                yield one("terminal_output", content);
            }
            case "cat" -> {
                Object n = a.get("file_name");
                if (!valid(n)) {
                    yield error("cat: '" + n + "': Invalid character");
                }
                if (isHere(n)) {
                    yield here(n) instanceof File f ? one("file_content", f.content)
                            : error("cat: '" + n + "': Is a directory");
                }
                yield error("cat: '" + n + "': No such file or directory");
            }
            case "find" -> find(a.get("path"), a.get("name"));
            case "wc" -> {
                Object mode = a.get("mode");
                Object n = a.get("file_name");
                if (!"l".equals(mode) && !"w".equals(mode) && !"c".equals(mode)) {
                    yield error("wc: invalid mode '" + Py.str(mode) + "'");
                }
                if (isHere(n) && here(n) instanceof File f) {
                    Map<String, Object> r = new LinkedHashMap<>();
                    switch ((String) mode) {
                        case "l" -> {
                            r.put("count", (long) Py.splitlines(f.content).size());
                            r.put("type", "lines");
                        }
                        case "w" -> {
                            r.put("count", (long) Py.split(f.content).size());
                            r.put("type", "words");
                        }
                        default -> {
                            r.put("count", (long) f.content.codePointCount(0, f.content.length()));
                            r.put("type", "characters");
                        }
                    }
                    yield r;
                }
                yield error("wc: " + Py.str(n) + ": No such file or directory");
            }
            case "sort" -> {
                Object n = a.get("file_name");
                if (isHere(n) && here(n) instanceof File f) {
                    List<String> lines = new ArrayList<>(Py.splitlines(f.content));
                    lines.sort(Py::codePoints);
                    yield one("sorted_content", String.join("\n", lines));
                }
                yield error("sort: " + Py.str(n) + ": No such file or directory");
            }
            case "grep" -> {
                Object n = a.get("file_name");
                if (isHere(n) && here(n) instanceof File f) {
                    Object pattern = a.get("pattern");
                    if (!(pattern instanceof String p)) {
                        throw Py.typeError("'in <string>' requires string as left operand, not " + Py.typeName(pattern));
                    }
                    List<Object> lines = new ArrayList<>();
                    for (String line : Py.splitlines(f.content)) {
                        if (line.contains(p)) {
                            lines.add(line);
                        }
                    }
                    yield one("matching_lines", lines);
                }
                yield error("grep: " + Py.str(n) + ": No such file or directory");
            }
            case "du" -> {
                long size = size(current);
                String text;
                if (Py.truthy(a.get("human_readable"))) {
                    double total = size;
                    String unit = null;
                    for (String u : new String[] {"B", "KB", "MB", "GB", "TB"}) {
                        if (total < 1024) {
                            unit = u;
                            break;
                        }
                        total /= 1024;
                    }
                    text = unit != null ? fixed(size, total, unit) : Py.fixed(total, 2) + " PB";
                } else {
                    text = size + " bytes";
                }
                yield one("disk_usage", text);
            }
            case "tail" -> {
                Object n = a.get("file_name");
                if (isHere(n) && here(n) instanceof File f) {
                    List<String> content = Py.splitlines(f.content);
                    long lines = Py.l(a.get("lines"));
                    if (lines > content.size()) {
                        lines = content.size();
                    }
                    int start = (int) (-lines < 0 ? Math.max(0, content.size() - lines) : Math.min(-lines, content.size()));
                    yield one("last_lines", String.join("\n", content.subList(start, content.size())));
                }
                yield error("tail: " + Py.str(n) + ": No such file or directory");
            }
            case "diff" -> {
                Object n1 = a.get("file_name1");
                Object n2 = a.get("file_name2");
                if (isHere(n1) && isHere(n2) && here(n1) instanceof File f1 && here(n2) instanceof File f2) {
                    List<String> c1 = Py.splitlines(f1.content);
                    List<String> c2 = Py.splitlines(f2.content);
                    List<String> lines = new ArrayList<>();
                    for (int i = 0; i < Math.min(c1.size(), c2.size()); i++) {
                        if (!c1.get(i).equals(c2.get(i))) {
                            lines.add("- " + c1.get(i) + "\n+ " + c2.get(i));
                        }
                    }
                    yield one("diff_lines", String.join("\n", lines));
                }
                yield error("diff: " + Py.str(n1) + " or " + Py.str(n2) + ": No such file or directory");
            }
            case "mv" -> move(a.get("source"), a.get("destination"), false);
            case "cp" -> move(a.get("source"), a.get("destination"), true);
            case "rm" -> {
                Object n = a.get("file_name");
                if (isHere(n)) {
                    current.contents.remove((String) n);
                    yield one("result", "'" + n + "' removed");
                }
                yield error("rm: cannot remove '" + Py.str(n) + "': No such file or directory");
            }
            case "rmdir" -> {
                Object n = a.get("dir_name");
                if (isHere(n)) {
                    if (here(n) instanceof Directory d) {
                        if (!d.contents.isEmpty()) {
                            yield error("rmdir: cannot remove '" + n + "': Directory not empty");
                        }
                        current.contents.remove((String) n);
                        yield one("result", "'" + n + "' removed");
                    }
                    yield error("rmdir: cannot remove '" + n + "': Not a directory");
                }
                yield error("rmdir: cannot remove '" + Py.str(n) + "': No such file or directory");
            }
            default -> throw new IllegalStateException(method);
        };
    }

    // f'{total_size:.2f} {unit}' where total_size is still the int when it is below 1024 bytes
    private static String fixed(long size, double total, String unit) {
        return ("B".equals(unit) ? Py.fixed(size, 2) : Py.fixed(total, 2)) + " " + unit;
    }

    private static long size(Object item) {
        if (item instanceof File f) {
            return f.content.getBytes(StandardCharsets.UTF_8).length;
        }
        long sum = 0;
        for (Object child : ((Directory) item).contents.values()) {
            sum += size(child);
        }
        return sum;
    }

    private Object cd(String folder) {
        folder = Py.rstrip(folder, '/');
        if (folder.isEmpty()) {
            folder = "/";
        }
        if (!folder.equals(".") && !folder.equals("..") && !folder.equals("/") && folder.contains("/")) {
            return error("cd: " + folder + ": Unsupported path. Only one folder level at a time is supported.");
        }
        if (folder.equals("..")) {
            if (current.parent != null) {
                current = current.parent;
            } else if (root.equals(current)) {
                return error("Current directory is already the root. Cannot go back.");
            } else {
                return error("cd: ..: No such directory");
            }
            return new LinkedHashMap<>();
        }
        Object target = navigate(folder);
        if (target instanceof Map<?, ?>) {
            return target;
        }
        current = (Directory) target;
        return one("current_working_directory", current.name);
    }

    private Object navigate(Object pathValue) {
        if (pathValue == null || ".".equals(pathValue)) {
            return current;
        }
        String path = pathValue instanceof String s ? s : Py.str(pathValue);
        if (path.equals("/")) {
            return root;
        }
        Directory dir = path.startsWith("/") ? root : current;
        for (String name : Py.strip(path, '/').split("/", -1)) {
            if (dir.item(name) instanceof Directory next) {
                dir = next;
            } else {
                return error("cd: '" + path + "': No such file or directory");
            }
        }
        return dir;
    }

    private Object find(Object path, Object name) {
        Object target = navigate(path);
        if (target instanceof Map<?, ?> m) {
            String message = String.valueOf(m.get("error"));
            if (message.startsWith("cd:")) {
                return error(message.replaceFirst("cd:", "find:"));
            }
            return target;
        }
        if (name != null && !(name instanceof String)) {
            throw Py.typeError("'in <string>' requires string as left operand, not " + Py.typeName(name));
        }
        List<Object> matches = new ArrayList<>();
        search((Directory) target, Py.rstrip(path instanceof String s ? s : Py.str(path), '/'), (String) name, matches);
        return one("matches", matches);
    }

    private static void search(Directory dir, String base, String name, List<Object> matches) {
        for (Map.Entry<String, Object> e : dir.contents.entrySet()) {
            String path = base + "/" + e.getKey();
            if (name == null || e.getKey().contains(name)) {
                matches.add(path);
            }
            if (e.getValue() instanceof Directory d) {
                search(d, path, name, matches);
            }
        }
    }

    private Object move(Object source, Object destination, boolean copy) {
        String verb = copy ? "cp" : "mv";
        String did = copy ? "copied" : "moved";
        if (!isHere(source)) {
            return error(verb + ": cannot " + (copy ? "copy" : "move") + " '" + Py.str(source)
                    + "': No such file or directory");
        }
        String src = (String) source;
        Object item = current.contents.get(src);
        if (!(destination instanceof String dest)) {
            throw Py.typeError("'in <string>' requires string as left operand, not " + Py.typeName(destination));
        }
        if (dest.contains("/")) {
            return error(verb + ": path not allowed in destination. Provide only a file or directory name.");
        }
        if (current.contents.containsKey(dest)) {
            if (current.contents.get(dest) instanceof Directory target) {
                // mv checks for the source's name in the directory; cp for "destination/source", never there
                if (!copy && target.contents.containsKey(src)) {
                    return error("mv: cannot move '" + src + "' to '" + dest + "/" + src + "': File exists");
                }
                if (!copy) {
                    current.contents.remove(src);
                }
                place(target, src, item, copy);
                return one("result", "'" + src + "' " + did + " to '" + dest + "/" + src + "'");
            }
            return error(verb + ": cannot " + (copy ? "copy" : "move") + " '" + src + "' to '" + dest
                    + "': Not a directory");
        }
        if (!copy) {
            current.contents.remove(src);
        }
        place(current, dest, item, copy);
        return one("result", "'" + src + "' " + did + " to '" + dest + "'");
    }

    private static void place(Directory into, String name, Object item, boolean copy) {
        if (item instanceof File f) {
            into.addFile(name, f.content);
        } else {
            into.addDirectory(name);
            Directory d = (Directory) into.contents.get(name);
            Map<String, Object> contents = ((Directory) item).contents;
            d.contents = copy ? new LinkedHashMap<>(contents) : contents;   // Python: .copy() or the same dict
        }
    }
}

plugins {
    id("brainiac.java-library")
}

// LWJGL's natives jar for the platform the build runs on (one module, org.lwjgl.natives,
// per platform, so only one can be on the module path).
val lwjglNatives: String = run {
    val os = System.getProperty("os.name").lowercase()
    val arm = System.getProperty("os.arch").let { it == "aarch64" || it == "arm64" }
    when {
        os.contains("windows") -> if (arm) "natives-windows-arm64" else "natives-windows"
        os.contains("mac") -> if (arm) "natives-macos-arm64" else "natives-macos"
        else -> if (arm) "natives-linux-arm64" else "natives-linux"
    }
}

dependencies {
    api(project(":brainiac-tensor"))
    // LWJGL is the one runtime dependency allowed: Vulkan bindings and the shaderc
    // shader compiler, no other libraries
    implementation(libs.lwjgl)
    implementation(libs.lwjgl.vulkan)
    implementation(variantOf(libs.lwjgl) { classifier(lwjglNatives) })
    // shaderc compiles the shaders generated for fused element-wise chains at run time
    implementation(libs.lwjgl.shaderc)
    implementation(variantOf(libs.lwjgl.shaderc) { classifier(lwjglNatives) })
    testImplementation(project(":brainiac-nn"))
    testRuntimeOnly(project(":brainiac-backend-cpu"))
}

// The shared GLSL is also read at run time, as the prelude of the shaders generated for fused
// element-wise chains
tasks.processResources {
    from("src/main/glsl") {
        include("*.glsl")
        into("io/github/zzuegg/brainiac/backend/vulkan/shaders")
    }
}

// The tests compare every operation with the CPU backend. They are skipped where no Vulkan
// driver is installed; CI installs lavapipe (Mesa's Vulkan driver for the CPU), which the
// backend only uses when asked to consider CPU devices.
tasks.test {
    jvmArgs(
        "--enable-native-access=ALL-UNNAMED",
        "--add-modules", "jdk.incubator.vector",
        "-Dbrainiac.vulkan.devices=all",
    )
    // -Pbrainiac.vulkan.validate=true runs the tests under the Khronos validation layer
    if (providers.gradleProperty("brainiac.vulkan.validate").orNull == "true") {
        jvmArgs("-Dbrainiac.vulkan.validate=true")
    }
    // -Pbench prints matrix product speeds (MatmulBenchmarkTest, MatvecBenchmarkTest); the
    // decode benchmark builds a 151936-column matrix on the heap, past the default 512 MB
    if (providers.gradleProperty("bench").isPresent) {
        jvmArgs("-Dbrainiac.bench=true")
        maxHeapSize = "4g"
        testLogging.showStandardStreams = true
    }
    // -Pbrainiac.vulkan.tune=false|auto|force: the kernel tuning (VulkanBackend); force measures again
    providers.gradleProperty("brainiac.vulkan.tune").orNull?.let {
        jvmArgs("-Dbrainiac.vulkan.tune=$it", "-Dbrainiac.vulkan.tuneLog=true")
    }
    // -Pbrainiac.vulkan.profile=true runs the tests with every dispatch timed (it must not change results)
    if (providers.gradleProperty("brainiac.vulkan.profile").orNull == "true") {
        jvmArgs("-Dbrainiac.vulkan.profile=true")
    }
    // -Pbrainiac.vulkan.diagnose=<case> compiles test shaders one by one (DriverDiagnosisTest)
    providers.gradleProperty("brainiac.vulkan.diagnose").orNull?.let {
        jvmArgs("-Dbrainiac.vulkan.diagnose=$it")
        testLogging.showStandardStreams = true
    }
}

// The shaders are compiled to SPIR-V ahead of time and kept in src/main/resources, so
// building needs no shader compiler. After changing src/main/glsl, run
// ./gradlew :brainiac-backend-vulkan:compileShaders (needs glslangValidator on the PATH).
abstract class CompileShaders @Inject constructor(private val exec: ExecOperations) : DefaultTask() {
    @get:InputDirectory
    abstract val sources: DirectoryProperty

    @get:OutputDirectory
    abstract val output: DirectoryProperty

    @TaskAction
    fun compile() {
        // every shader once per number format (random is float32 only); matmul twice more:
        // 64 x 64 and 32 x 32 output tiles; matmul_packed for 1, 2, 4 and 8 rows
        val types = listOf("f32", "f64", "f16", "bf16")
        val variants = mapOf(
            "matmul" to listOf("matmul64" to listOf("-DW=4"), "matmul32" to listOf("-DW=2"),
                // times a packed matrix, staged from its levels
                "matmul64p" to listOf("-DW=4", "-DPACKED"), "matmul32p" to listOf("-DW=2", "-DPACKED"),
                // operands read through strides: a transposed matrix in place
                *listOf("" to emptyList(), "a" to listOf("-DA_T"), "b" to listOf("-DB_T"),
                        "ab" to listOf("-DA_T", "-DB_T")).flatMap { (t, flags) ->
                    listOf("matmul64s$t" to listOf("-DW=4", "-DSTRIDED") + flags,
                            "matmul32s$t" to listOf("-DW=2", "-DSTRIDED") + flags)
                }.toTypedArray()),
            // tile shapes the per-device tuning picks from (VulkanBackend.COOP_SHAPES)
            "matmul_coop" to listOf("" to emptyList(), "k64" to listOf("-DBK=64"), "m64" to listOf("-DBM=64", "-DSGR=2"),
                    "n256" to listOf("-DBN=256"), "m256" to listOf("-DBM=256"), "t44" to listOf("-DSGR=2", "-DSGC=4"),
                    "v" to listOf("-DVEC"), "t44v" to listOf("-DSGR=2", "-DSGC=4", "-DVEC"), "k64v" to listOf("-DBK=64", "-DVEC"))
                .flatMap { (v, d) -> listOf("matmul_coop$v" to d, "matmul_coop_packed$v" to d + "-DPACKED",
                        // float32 products whose rows were rounded to float16 once beforehand
                        "matmul_coop_packedh$v" to d + "-DPACKED" + "-DA_HALF",
                        // and with those rows read straight from memory (no shared tile of them)
                        "matmul_coop_packedhd$v" to d + "-DPACKED" + "-DA_HALF" + "-DA_DIRECT") },
            // the integer product, and variants for finding what a driver fails to compile
            "matmul_coop_q8" to listOf("matmul_coop_q8" to emptyList(), "matmul_coop_q8b" to listOf("-DBYTES"),
                    "matmul_coop_q8n" to listOf("-DNO_FLUSH"), "matmul_coop_q8bn" to listOf("-DBYTES", "-DNO_FLUSH")),
            "matmul_packed" to listOf(1, 2, 4, 8).map { "matmul_packed$it" to listOf("-DROWS=$it") },
            "matmul_packed_wide" to listOf("matmul_packed_wide" to emptyList(),
                    "matmul_packed_wide4" to listOf("-DROWS=4")),
            "matmul_crumbs_dot" to listOf(2, 4, 8).map { "matmul_crumbs_dot$it" to listOf("-DROWS=$it") },
            "matmul_vec" to listOf(1, 2, 4, 8).map { "matmul_vec$it" to listOf("-DROWS=$it") },
            "matmul_vect" to listOf(1, 2, 4, 8).flatMap { listOf("matmul_vect$it" to listOf("-DROWS=$it"), "matmul_vect${it}n" to listOf("-DROWS=$it", "-DLANES=32")) },
            // register arrays sized for the head: 32 keeps more work groups resident
            "attention_dq" to listOf("attention_dq" to emptyList(), "attention_dq32" to listOf("-DATT_D=32")),
            "attention_dkv" to listOf("attention_dkv" to emptyList(), "attention_dkv32" to listOf("-DATT_D=32")),
            // flash decoding: the keys of a row shared out among work groups (the last piece of a row joins them)
            "attention" to listOf("attention" to emptyList(), "attention_split" to listOf("-DSPLIT")),
            "latent_attention" to listOf("latent_attention" to emptyList(),
                    "latent_attention_split" to listOf("-DSPLIT")),
            "attention_q8" to listOf("attention_q8" to emptyList(), "attention_q4" to listOf("-DQ4")),
            // tiled for long caches: plain, 8-bit rows, and 4-bit rows
            "attention_tile" to listOf("attention_tile" to emptyList(),
                    "attention_tile_q8" to listOf("-DQ8"),
                    "attention_tile_q4" to listOf("-DQ4")),
            // per-64-key-block min/max bounds for exact upper-bound sparse attention pruning
            "kv_block_bounds" to listOf("kv_block_bounds_q8" to emptyList(),
                    "kv_block_bounds_q4" to listOf("-DQ4")),
            // cooperative-matrix Q8 flash attention for 256-, 128- and 64-component heads
            "attention_coop_q8" to listOf("attention_coop_q8" to emptyList(),
                    "attention_coop_q8_128" to listOf("-DD=128"),
                    "attention_coop_q8_64" to listOf("-DD=64")),
        )
        val dir = sources.get().asFile
        output.get().asFile.listFiles { f -> f.name.endsWith(".spv") }?.forEach { it.delete() }
        dir.listFiles { f -> f.name.endsWith(".comp") }!!.sorted().forEach { src ->
            val base = src.name.removeSuffix(".comp")
            for ((name, defines) in variants[base] ?: listOf(base to emptyList())) {
                // cooperative matrices: float16, and float32 rounded to it
                for (type in if (base == "random") listOf("") else if (base == "matmul_coop") listOf("f16", "f32")
                        else if (base == "matmul_coop_q8" || base == "quantize_act8" || base == "matmul_crumbs_dot"
                        || base == "attention_coop_q8" || base == "kv_block_bounds") listOf("f32") else types) {
                    val file = if (type.isEmpty()) "$name.spv" else "${name}_$type.spv"
                    val typeDefine = if (type.isEmpty()) emptyList() else listOf("-DTYPE_" + type.uppercase())
                    exec.exec {
                        workingDir = dir
                        commandLine(listOf("glslangValidator", "-V", "--target-env", "vulkan1.2") + defines
                                + typeDefine + listOf("-o", output.file(file).get().asFile.absolutePath, src.name))
                    }
                    // float64 unary and activation once more per operation: AMD's LLPC compiler
                    // crashes on the switch over all of them (counts: UnaryOp, ActivationOp); optimized, so
                    // the switch is gone from the SPIR-V
                    val ops = mapOf("unary" to 17, "activation" to 16)[base]
                    if (type == "f64" && ops != null) {
                        for (op in 0 until ops) {
                            exec.exec {
                                workingDir = dir
                                commandLine(listOf("glslangValidator", "-V", "--target-env", "vulkan1.2", "-Os", "-DOP=$op")
                                        + typeDefine + listOf("-o",
                                        output.file("${name}_${type}_$op.spv").get().asFile.absolutePath, src.name))
                            }
                        }
                    }
                }
            }
        }
    }
}

tasks.register<CompileShaders>("compileShaders") {
    group = "build"
    description = "Compiles the GLSL compute shaders to SPIR-V (needs glslangValidator)."
    sources = layout.projectDirectory.dir("src/main/glsl")
    output = layout.projectDirectory.dir("src/main/resources/io/github/zzuegg/brainiac/backend/vulkan/shaders")
}

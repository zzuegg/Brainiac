plugins {
    id("brainiac.java-library")
}

// Experimental, untested research ideas built on the core library. Nothing in the core
// depends on this module, and its API may change or disappear at any time.
dependencies {
    api(project(":brainiac-nn"))
    api(project(":brainiac-train"))
    api(project(":brainiac-data"))
    api(project(":brainiac-rl"))
    api(project(":brainiac-evolve"))
    api(project(":brainiac-llm"))
    testRuntimeOnly(project(":brainiac-backend-cpu"))
}

tasks.test {
    jvmArgs("--enable-native-access=ALL-UNNAMED")
}

// Runs one experiment's main class with every backend available, so that --device gpu finds
// CUDA, HIP or Vulkan: ./gradlew :brainiac-experiments:runExperiment -Pmain=<class> -Pargs="..."
val experimentRuntime by configurations.creating
dependencies {
    experimentRuntime(project(":brainiac-backend-cpu"))
    experimentRuntime(project(":brainiac-backend-cuda"))
    experimentRuntime(project(":brainiac-backend-hip"))
    experimentRuntime(project(":brainiac-backend-vulkan"))
}

tasks.register<JavaExec>("runExperiment") {
    description = "Runs an experiment's main class: -Pmain=<fully qualified class> -Pargs=\"...\" [-Pheap=24g]"
    group = "application"
    classpath = sourceSets.main.get().runtimeClasspath + experimentRuntime
    mainClass = providers.gradleProperty("main")
    args = providers.gradleProperty("args").orElse("").get().split(" ").filter { it.isNotBlank() }
    jvmArgs("--add-modules", "jdk.incubator.vector", "--enable-native-access=ALL-UNNAMED",
        "-Xmx" + providers.gradleProperty("heap").orElse("16g").get())
    javaLauncher = javaToolchains.launcherFor { languageVersion = java.toolchain.languageVersion }
}

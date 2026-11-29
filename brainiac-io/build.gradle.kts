plugins {
    id("brainiac.java-library")
}

dependencies {
    api(project(":brainiac-tensor"))
    api(project(":brainiac-data"))
    testRuntimeOnly(project(":brainiac-backend-cpu"))
    testRuntimeOnly(project(":brainiac-backend-vulkan"))
    testRuntimeOnly(project(":brainiac-backend-cuda"))
    testRuntimeOnly(project(":brainiac-backend-hip"))
}

// -PtestDevice=vulkan, cuda or hip (or part of a device name) runs the tests on that device
tasks.test {
    val device = providers.gradleProperty("testDevice").getOrElse("cpu")
    systemProperty("brainiac.test.device", device)
    jvmArgs("--enable-native-access=ALL-UNNAMED")
    // the CPU backend's SIMD kernels, which multiply GGUF blocks in place (readsMatricesInPlace)
    jvmArgs("--add-modules", "jdk.incubator.vector")
    if (device != "cpu") {
        jvmArgs("-Dbrainiac.vulkan.devices=all")   // lavapipe counts too
    }
}

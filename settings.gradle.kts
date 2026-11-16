pluginManagement {
    includeBuild("build-logic")
}

dependencyResolutionManagement {
    repositoriesMode = RepositoriesMode.FAIL_ON_PROJECT_REPOS
    repositories {
        mavenCentral()
    }
}

rootProject.name = "brainiac-root"

include(
    "brainiac-tensor",
    "brainiac-backend-cpu",
    "brainiac-backend-vulkan",
    "brainiac-backend-cuda",
    "brainiac-backend-hip",
    "brainiac-autograd",
    "brainiac-nn",
    "brainiac-train",
    "brainiac-data",
    "brainiac-io",
    "brainiac-llm",
    "brainiac-audio",
    "brainiac-diffusion",
    "brainiac-rl",
    "brainiac-evolve",
    "brainiac-race",
    "brainiac",
    "brainiac-examples",
    "brainiac-benchmarks",
    "brainiac-experiments",
    "brainiac-studio",
    "brainiac-cloud",
)

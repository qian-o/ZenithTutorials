# ZenithTutorials

Runnable tutorial sources for [Zenith.NET](https://github.com/qian-o/Zenith.NET) and its official extensions.

## Build and Run

Install the .NET 11 SDK, then build and run the project:

```shell
dotnet build ZenithTutorials.slnx
dotnet run --project ZenithTutorials/ZenithTutorials.csproj
```

Running the project opens the window directly with an ImGui overlay and tutorial selector, allowing you to switch between tutorials at runtime.

The shared host creates the window, graphics context, swap chain, ImGui overlay, and command buffers; each renderer records one workload. It uses DirectX 12 on Windows, Metal on macOS, and Vulkan on Linux (Wayland or X11). Tutorials that require optional hardware features are automatically disabled in the selector when unsupported by the active device.

## Tutorials

### Core

| # | Tutorial | Renderer | Shader |
| --- | --- | --- | --- |
| 1 | Hello Triangle | [HelloTriangleRenderer.cs](ZenithTutorials/Renderers/HelloTriangleRenderer.cs) | [HelloTriangle.slang](ZenithTutorials/Assets/Shaders/HelloTriangle.slang) |
| 2 | Spinning Cube | [SpinningCubeRenderer.cs](ZenithTutorials/Renderers/SpinningCubeRenderer.cs) | [SpinningCube.slang](ZenithTutorials/Assets/Shaders/SpinningCube.slang) |
| 3 | Textured Quad | [TexturedQuadRenderer.cs](ZenithTutorials/Renderers/TexturedQuadRenderer.cs) | [TexturedQuad.slang](ZenithTutorials/Assets/Shaders/TexturedQuad.slang) |
| 4 | Compute Shader | [ComputeShaderRenderer.cs](ZenithTutorials/Renderers/ComputeShaderRenderer.cs) | [ComputeShader.slang](ZenithTutorials/Assets/Shaders/ComputeShader.slang) |
| 5 | Indirect Drawing | [IndirectDrawingRenderer.cs](ZenithTutorials/Renderers/IndirectDrawingRenderer.cs) | [IndirectDrawing.slang](ZenithTutorials/Assets/Shaders/IndirectDrawing.slang) |
| 6 | Ray Tracing | [RayTracingRenderer.cs](ZenithTutorials/Renderers/RayTracingRenderer.cs) | [RayTracing.slang](ZenithTutorials/Assets/Shaders/RayTracing.slang) |
| 7 | Mesh Shading | [MeshShadingRenderer.cs](ZenithTutorials/Renderers/MeshShadingRenderer.cs) | [MeshShading.slang](ZenithTutorials/Assets/Shaders/MeshShading.slang) |

### Extensions

| # | Tutorial | Package | Renderer | Shader |
| --- | --- | --- | --- | --- |
| 8 | ImGui | `Zenith.NET.Extensions.ImGui` | [ImGuiRenderer.cs](ZenithTutorials/Renderers/ImGuiRenderer.cs) | — |
| 9 | Skia | `Zenith.NET.Extensions.Skia` | [SkiaRenderer.cs](ZenithTutorials/Renderers/SkiaRenderer.cs) | — |
| 10 | Super Resolution | `Zenith.NET.Extensions.Upscaling` | [SuperResolutionRenderer.cs](ZenithTutorials/Renderers/SuperResolutionRenderer.cs) | [SuperResolution.slang](ZenithTutorials/Assets/Shaders/SuperResolution.slang) |
| 11 | Ray Reconstruction | `Zenith.NET.Extensions.Upscaling` | [RayReconstructionRenderer.cs](ZenithTutorials/Renderers/RayReconstructionRenderer.cs) | [RayReconstruction.slang](ZenithTutorials/Assets/Shaders/RayReconstruction.slang) |
| 12 | Frame Generation | `Zenith.NET.Extensions.Upscaling` | [FrameGenerationRenderer.cs](ZenithTutorials/Renderers/FrameGenerationRenderer.cs) | [FrameGeneration.slang](ZenithTutorials/Assets/Shaders/FrameGeneration.slang) |

## Shared Host

- [Program.cs](ZenithTutorials/Program.cs)
- [App.cs](ZenithTutorials/App.cs)
- [Renderer.cs](ZenithTutorials/Renderer.cs)
- [Handlers/ImGuiHandler.cs](ZenithTutorials/Handlers/ImGuiHandler.cs)
- [Helpers/CocoaHelper.cs](ZenithTutorials/Helpers/CocoaHelper.cs)
- [Helpers/GeometryHelper.cs](ZenithTutorials/Helpers/GeometryHelper.cs)
- [Helpers/ImGuiHelper.cs](ZenithTutorials/Helpers/ImGuiHelper.cs)

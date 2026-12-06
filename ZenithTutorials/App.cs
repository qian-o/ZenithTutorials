using System.Numerics;
using Hexa.NET.ImGui;
using Silk.NET.GLFW;
using Silk.NET.Input;
using Silk.NET.Maths;
using Silk.NET.Windowing;
using Zenith.NET;
using Zenith.NET.DirectX12;
using Zenith.NET.Extensions.ImageSharp;
using Zenith.NET.Extensions.ImGui;
using Zenith.NET.Extensions.Skia;
using Zenith.NET.Extensions.Upscaling;
using Zenith.NET.Metal;
using Zenith.NET.Vulkan;
using ZenithTutorials.Handlers;
using ZenithTutorials.Helpers;
using ZenithTutorials.Renderers;
using Buffer = Zenith.NET.Buffer;

namespace ZenithTutorials;

internal static unsafe class App
{
    public const PixelFormat ColorFormat = PixelFormat.B8G8R8A8UNorm;

    public static readonly Vector4 ClearColor = new(0.04f, 0.052f, 0.075f, 1.0f);

    private static readonly (string Category, string Name, bool IsSupported, Func<Renderer> Create)[] Tutorials;

    private static readonly IWindow window;
    private static readonly IInputContext input;
    private static readonly ImGuiHandler imGui;
    private static readonly FrameGenerationSwapChain swapChain;

    private static Renderer renderer;
    private static int activeIndex;
    private static int pendingIndex;

    static App()
    {
        if (!OperatingSystem.IsWindows() && !OperatingSystem.IsMacOS() && !OperatingSystem.IsLinux())
        {
            throw new PlatformNotSupportedException("This application only supports Windows, macOS, and Linux.");
        }

        if (OperatingSystem.IsWindows())
        {
            Context = GraphicsContext.CreateDirectX12(useValidationLayer: true);
        }
        else if (OperatingSystem.IsMacOS())
        {
            Context = GraphicsContext.CreateMetal(useValidationLayer: true);
        }
        else
        {
            Context = GraphicsContext.CreateVulkan(useValidationLayer: true);
        }

        Context.ValidationMessage += static (_, args) =>
        {
            // These validation messages are caused by known issues in third-party FSR and Skia backends.
            if (args.Message.Contains("vkCmdDispatch(): the storage image descriptor", StringComparison.Ordinal)
                || args.Message.StartsWith("ID3D12DescriptorHeap::GetGPUDescriptorHandleForHeapStart:", StringComparison.Ordinal)
                || args.Message.StartsWith("ID3D12Device::CreateSampler2:", StringComparison.Ordinal)
                || args.Message.StartsWith("ID3D12CommandList::ClearRenderTargetView:", StringComparison.Ordinal))
            {
                return;
            }

            Console.WriteLine($"[{args.Severity}] {args.Message}");
        };

        Context.InitializeSkia();
        Context.InitializeUpscaling();

        Tutorials =
        [
            ("Core", "Hello Triangle", true, static () => new HelloTriangleRenderer()),
            ("Core", "Spinning Cube", true, static () => new SpinningCubeRenderer()),
            ("Core", "Textured Quad", true, static () => new TexturedQuadRenderer()),
            ("Core", "Compute Shader", true, static () => new ComputeShaderRenderer()),
            ("Core", "Indirect Drawing", true, static () => new IndirectDrawingRenderer()),
            ("Core", "Ray Tracing", Context.Capabilities.RayTracingSupported, static () => new RayTracingRenderer()),
            ("Core", "Mesh Shading", Context.Capabilities.MeshShadingSupported, static () => new MeshShadingRenderer()),
            ("Extensions", "ImGui", true, static () => new ImGuiRenderer()),
            ("Extensions", "Skia", true, static () => new SkiaRenderer()),
            ("Extensions", "Super Resolution", Context.Capabilities.SuperResolutionSupported, static () => new SuperResolutionRenderer()),
            ("Extensions", "Ray Reconstruction", Context.Capabilities.RayTracingSupported && Context.Capabilities.RayReconstructionSupported, static () => new RayReconstructionRenderer()),
            ("Extensions", "Frame Generation", Context.Capabilities.FrameGenerationSupported, static () => new FrameGenerationRenderer())
        ];

        window = Window.Create(WindowOptions.Default with
        {
            Size = new(1280, 720),
            API = GraphicsAPI.None,
            Title = "Tutorials - Zenith.NET"
        });
        window.Initialize();
        window.Center();

        input = window.CreateInput();
        imGui = new(input);

        Context.InitializeImGui(imGui, new()
        {
            ColorFormats = [ColorFormat],
            SampleCount = SampleCount.Count1
        }, ImGuiColorSpace.Legacy);

        swapChain = Context.CreateFrameGenerationSwapChain(new()
        {
            Surface = CreateSurface(),
            Format = ColorFormat,
            IsVerticalSyncEnabled = true
        });

        renderer = Tutorials[0].Create();
    }

    public static GraphicsContext Context { get; }

    public static uint PhysicalWidth => (uint)window.FramebufferSize.X;

    public static uint PhysicalHeight => (uint)window.FramebufferSize.Y;

    public static uint LogicalWidth => (uint)MathF.Round(PhysicalWidth / DpiScale.X);

    public static uint LogicalHeight => (uint)MathF.Round(PhysicalHeight / DpiScale.Y);

    public static Vector2 DpiScale
    {
        get
        {
            if (window.Monitor is null)
            {
                return Vector2.One;
            }

            GlfwProvider.GLFW.Value.GetMonitorContentScale(GlfwProvider.GLFW.Value.GetMonitors(out _)[window.Monitor.Index], out float scaleX, out float scaleY);

            return new(scaleX, scaleY);
        }
    }

    public static float AspectRatio => PhysicalHeight > 0 ? (float)PhysicalWidth / PhysicalHeight : 1.0f;

    public static void Run()
    {
        window.Update += OnUpdate;
        window.Render += OnRender;
        window.FramebufferResize += OnFramebufferResize;

        window.Run();

        window.FramebufferResize -= OnFramebufferResize;
        window.Render -= OnRender;
        window.Update -= OnUpdate;

        Context.GraphicsQueue.Timeline.Signal().Wait();

        renderer.Dispose();
        swapChain.Dispose();
        imGui.Dispose();
        input.Dispose();
        window.Dispose();

        Context.Dispose();
    }

    public static Vector2 ToLogicalPosition(Vector2 position)
    {
        if (window.Size.X is 0 || window.Size.Y is 0)
        {
            return Vector2.Zero;
        }

        return position * (Vector2)window.FramebufferSize / ((Vector2)window.Size * DpiScale);
    }

    public static Buffer CreateBuffer<T>(ReadOnlySpan<T> data, BufferUsages usages) where T : unmanaged
    {
        uint sizeInBytes = (uint)(sizeof(T) * data.Length);

        Buffer buffer = Context.CreateBuffer(new()
        {
            SizeInBytes = sizeInBytes,
            StrideInBytes = (uint)sizeof(T),
            Usages = usages | BufferUsages.TransferDst,
            Residency = MemoryResidency.GpuOnly
        });

        CommandBuffer commandBuffer = Context.TransferQueue.CommandBuffer();

        fixed (T* pointer = data)
        {
            commandBuffer.Upload(buffer, 0, new()
            {
                Pointer = (nint)pointer,
                SizeInBytes = sizeInBytes
            });
        }

        commandBuffer.Submit().Wait();

        return buffer;
    }

    public static Buffer CreateConstantBuffer<T>() where T : unmanaged
    {
        return Context.CreateBuffer(new()
        {
            SizeInBytes = (uint)sizeof(T),
            Usages = BufferUsages.Constant,
            Residency = MemoryResidency.CpuWriteOnly
        });
    }

    public static Texture LoadTexture(string file, bool srgb = false, bool generateMipmaps = true)
    {
        return Context.LoadTextureFromFile(Path.Combine(AppContext.BaseDirectory, "Assets", "Textures", file), srgb, generateMipmaps);
    }

    public static Shader LoadShader(string file, string entryPoint)
    {
        return Context.CreateShader(ZenithCompiler.CompileFromFile(Context.GraphicsApi, Path.Combine(AppContext.BaseDirectory, "Assets", "Shaders", file), entryPoint));
    }

    private static void OnUpdate(double deltaSeconds)
    {
        if (PhysicalWidth is 0 || PhysicalHeight is 0)
        {
            return;
        }

        if (pendingIndex != activeIndex)
        {
            SwitchTutorial(pendingIndex);
        }

        renderer.Update(deltaSeconds);

        Context.BeginImGuiFrame(Math.Max(deltaSeconds, 0.0001), LogicalWidth, LogicalHeight, DpiScale);

        ImGuiHelper.Overlay(DrawOverlay);
        ImGuiHelper.Settings(DrawSettings);

        renderer.DrawUI();
    }

    private static void OnRender(double deltaSeconds)
    {
        if (PhysicalWidth is 0 || PhysicalHeight is 0)
        {
            return;
        }

        CommandBuffer commandBuffer = Context.GraphicsQueue.CommandBuffer();
        Texture drawable = swapChain.Drawable;
        FrameGenerationSwapChainArgs? frameGenerationArgs;

        if (renderer.Output is not null)
        {
            frameGenerationArgs = renderer.Render(commandBuffer, drawable, deltaSeconds);

            commandBuffer.Transition(drawable, default, TextureLayout.Undefined, TextureLayout.ColorAttachment);
            Context.EndImGuiFrame(commandBuffer, ColorAttachment.Clear(drawable, ClearColor));
        }
        else
        {
            commandBuffer.Transition(drawable, default, TextureLayout.Undefined, TextureLayout.ColorAttachment);
            frameGenerationArgs = renderer.Render(commandBuffer, drawable, deltaSeconds);
            Context.EndImGuiFrame(commandBuffer, ColorAttachment.Load(drawable));
        }

        commandBuffer.Transition(drawable, default, TextureLayout.ColorAttachment, TextureLayout.Sampled);

        commandBuffer.Submit();

        if (frameGenerationArgs is FrameGenerationSwapChainArgs args)
        {
            swapChain.Present(args);
        }
        else
        {
            swapChain.Present();
        }
    }

    private static void OnFramebufferResize(Vector2D<int> size)
    {
        if (PhysicalWidth is 0 || PhysicalHeight is 0)
        {
            return;
        }

        Context.GraphicsQueue.Timeline.Signal().Wait();

        swapChain.Resize(PhysicalWidth, PhysicalHeight);
        renderer.Resize(PhysicalWidth, PhysicalHeight);
    }

    private static void SwitchTutorial(int index)
    {
        if (!Tutorials[index].IsSupported)
        {
            pendingIndex = activeIndex;

            return;
        }

        Context.GraphicsQueue.Timeline.Signal().Wait();

        renderer.Dispose();
        renderer = Tutorials[index].Create();
        activeIndex = index;
    }

    private static void DrawOverlay()
    {
        float framerate = ImGui.GetIO().Framerate * (renderer.IsFrameGenerationEnabled ? 2.0f : 1.0f);

        ImGui.Text(Context.Capabilities.DeviceName);
        ImGui.Text($"GraphicsApi: {Context.GraphicsApi}");
        ImGui.Text($"FPS: {framerate:F1}");
    }

    private static void DrawSettings()
    {
        if (ImGui.BeginCombo("Tutorial", $"{activeIndex + 1}. {Tutorials[activeIndex].Name}", ImGuiComboFlags.HeightLarge))
        {
            string? currentCategory = null;
            for (int i = 0; i < Tutorials.Length; i++)
            {
                if (!string.Equals(currentCategory, Tutorials[i].Category, StringComparison.Ordinal))
                {
                    currentCategory = Tutorials[i].Category;
                    ImGui.SeparatorText(currentCategory);
                }

                ImGui.BeginDisabled(!Tutorials[i].IsSupported);

                bool isSelected = activeIndex == i;
                if (ImGui.Selectable($"{i + 1}. {Tutorials[i].Name}", isSelected))
                {
                    pendingIndex = i;
                }

                if (isSelected)
                {
                    ImGui.SetItemDefaultFocus();
                }

                ImGui.EndDisabled();
            }

            ImGui.EndCombo();
        }

        if (renderer.HasSettings)
        {
            ImGui.Separator();
            renderer.DrawSettings();
        }
    }

    private static Surface CreateSurface()
    {
        if (OperatingSystem.IsWindows())
        {
            return Surface.Win32(window.Native!.Win32!.Value.Hwnd, PhysicalWidth, PhysicalHeight);
        }

        if (OperatingSystem.IsMacOS())
        {
            return Surface.Apple(CocoaHelper.CreateLayer(window.Native!.Cocoa!.Value), PhysicalWidth, PhysicalHeight);
        }

        if (window.Native!.Wayland is (nint display, nint surface))
        {
            return Surface.Wayland(display, surface, PhysicalWidth, PhysicalHeight);
        }

        return Surface.Xlib(window.Native.X11!.Value.Display, (nint)window.Native.X11.Value.Window, PhysicalWidth, PhysicalHeight);
    }
}

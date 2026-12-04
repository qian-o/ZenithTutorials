using Hexa.NET.ImGui;
using Silk.NET.Input;
using Silk.NET.Maths;
using Silk.NET.Windowing;
using Zenith.NET.DirectX12;
using Zenith.NET.Extensions.ImageSharp;
using Zenith.NET.Extensions.ImGui;
using Zenith.NET.Metal;
using Zenith.NET.Vulkan;
using ZenithTutorials.Renderers;

namespace ZenithTutorials;

internal static unsafe class App
{
    public const PixelFormat ColorFormat = PixelFormat.B8G8R8A8UNorm;

    public static readonly Vector4 ClearColor = new(0.04f, 0.052f, 0.075f, 1.0f);

    private static readonly (string Category, string Name, Func<Renderer> Create)[] Tutorials =
    [
        ("Core", "Hello Triangle", static () => new HelloTriangleRenderer()),
        ("Core", "Spinning Cube", static () => new SpinningCubeRenderer()),
        ("Core", "Textured Quad", static () => new TexturedQuadRenderer()),
        ("Core", "Compute Shader", static () => new ComputeShaderRenderer()),
        ("Core", "Indirect Drawing", static () => new IndirectDrawingRenderer()),
        ("Core", "Ray Tracing", static () => new RayTracingRenderer()),
        ("Core", "Mesh Shading", static () => new MeshShadingRenderer()),
        ("Extensions", "ImGui", static () => new ImGuiRenderer()),
        ("Extensions", "Skia", static () => new SkiaRenderer()),
        ("Extensions", "Super Resolution", static () => new SuperResolutionRenderer()),
        ("Extensions", "Ray Reconstruction", static () => new RayReconstructionRenderer()),
        ("Extensions", "Frame Generation", static () => new FrameGenerationRenderer())
    ];

    private static IWindow? window;
    private static IInputContext? input;
    private static ImGuiController? imGuiController;
    private static SwapChain? swapChain;
    private static TexturePresenter? texturePresenter;
    private static Renderer? renderer;
    private static string? unsupportedMessage;
    private static int activeIndex = -1;
    private static int pendingIndex;

    static App()
    {
        if (OperatingSystem.IsWindows())
        {
            Context = GraphicsContext.CreateDirectX12(useValidationLayer: true);
        }
        else if (OperatingSystem.IsMacOS())
        {
            Context = GraphicsContext.CreateMetal(useValidationLayer: true);
        }
        else if (OperatingSystem.IsLinux())
        {
            Context = GraphicsContext.CreateVulkan(useValidationLayer: true);
        }
        else
        {
            throw new PlatformNotSupportedException("The tutorials support Windows, macOS, and Linux.");
        }

        Context.ValidationMessage += static (_, args) =>
        {
            // Ignore known benign validation messages emitted by third-party FSR and Skia backends.
            if (args.Message.Contains("vkCmdDispatch(): the storage image descriptor", StringComparison.Ordinal)
                || args.Message.Contains("ID3D12DescriptorHeap::GetGPUDescriptorHandleForHeapStart:", StringComparison.Ordinal)
                || args.Message.Contains("ID3D12Device::CreateSampler2:", StringComparison.Ordinal)
                || args.Message.Contains("ID3D12CommandList::ClearRenderTargetView:", StringComparison.Ordinal))
            {
                return;
            }

            Console.WriteLine($"[{args.Severity}] {args.Message}");
        };
    }

    public static GraphicsContext Context { get; }

    public static uint Width => (uint)(window?.FramebufferSize.X ?? 0);

    public static uint Height => (uint)(window?.FramebufferSize.Y ?? 0);

    public static uint LogicalWidth => (uint)(window?.Size.X ?? 0);

    public static uint LogicalHeight => (uint)(window?.Size.Y ?? 0);

    public static Vector2 DpiScale => window is not null && window.Size.X > 0 && window.Size.Y > 0 ? new((float)window.FramebufferSize.X / window.Size.X, (float)window.FramebufferSize.Y / window.Size.Y) : Vector2.One;

    public static float AspectRatio => Height > 0 ? (float)Width / Height : 1.0f;

    public static void Run()
    {
        pendingIndex = 0;
        activeIndex = -1;

        try
        {
            window = Window.Create(WindowOptions.Default with
            {
                Size = new(1280, 720),
                API = GraphicsAPI.None,
                Title = "Zenith.NET Tutorials"
            });

            window.Initialize();
            window.Center();

            input = window.CreateInput();
            imGuiController = new(input);

            Context.InitializeImGui(imGuiController, new()
            {
                ColorFormats = [ColorFormat],
                SampleCount = SampleCount.Count1
            }, ImGuiColorSpace.Legacy);

            swapChain = Context.CreateSwapChain(new()
            {
                Surface = CreateSurface(window),
                Format = ColorFormat,
                IsVerticalSyncEnabled = true
            });

            window.Update += OnUpdate;
            window.Render += OnRender;
            window.FramebufferResize += OnFramebufferResize;

            window.Run();
        }
        finally
        {
            window?.FramebufferResize -= OnFramebufferResize;
            window?.Render -= OnRender;
            window?.Update -= OnUpdate;

            Context.GraphicsQueue.Timeline.Signal().Wait();

            renderer?.Dispose();
            texturePresenter?.Dispose();
            swapChain?.Dispose();
            imGuiController?.Dispose();
            input?.Dispose();
            window?.Dispose();

            Context.Dispose();
        }
    }

    public static void PresentTexture(CommandBuffer commandBuffer, Texture drawable, Texture texture, bool fitToWindow)
    {
        (texturePresenter ??= new()).Present(commandBuffer, drawable, texture, fitToWindow);
    }

    public static Buffer LoadBuffer<T>(ReadOnlySpan<T> data, BufferUsages usages) where T : unmanaged
    {
        uint sizeInBytes = (uint)(sizeof(T) * data.Length);

        Buffer buffer = Context.CreateBuffer(new()
        {
            SizeInBytes = sizeInBytes,
            StrideInBytes = (uint)sizeof(T),
            Usages = usages,
            Residency = MemoryResidency.CpuWriteOnly
        });

        fixed (T* pointer = data)
        {
            buffer.Upload(0, new()
            {
                Pointer = (nint)pointer,
                SizeInBytes = sizeInBytes
            });
        }

        return buffer;
    }

    public static Texture LoadTexture(string file, bool srgb, bool mipmaps)
    {
        return Context.LoadTextureFromFile(Path.Combine(AppContext.BaseDirectory, "Assets", "Textures", file), srgb, mipmaps);
    }

    public static Shader LoadShader(string file, string entryPoint)
    {
        return Context.CreateShader(ZenithCompiler.CompileFromFile(Context.GraphicsApi, Path.Combine(AppContext.BaseDirectory, "Assets", "Shaders", file), entryPoint));
    }

    private static Surface CreateSurface(IWindow targetWindow)
    {
        if (OperatingSystem.IsWindows())
        {
            return Surface.Win32(targetWindow.Native!.Win32!.Value.Hwnd, Width, Height);
        }

        if (OperatingSystem.IsMacOS())
        {
            return Surface.Apple(CocoaHelper.CreateLayer(targetWindow.Native!.Cocoa!.Value), Width, Height);
        }

        if (targetWindow.Native!.Wayland.HasValue)
        {
            return Surface.Wayland(targetWindow.Native.Wayland.Value.Display, targetWindow.Native.Wayland.Value.Surface, Width, Height);
        }

        return Surface.Xlib(targetWindow.Native.X11!.Value.Display, (nint)targetWindow.Native.X11.Value.Window, Width, Height);
    }

    private static void OnUpdate(double deltaSeconds)
    {
        if (Width is 0 || Height is 0)
        {
            return;
        }

        if (pendingIndex != activeIndex)
        {
            SwitchTutorial(pendingIndex);
        }

        renderer?.Update(deltaSeconds);

        Context.BeginImGuiFrame(Math.Max(deltaSeconds, 1e-4), LogicalWidth, LogicalHeight, DpiScale);

        DrawOverlay();
        DrawTutorials();

        renderer?.DrawUI();
    }

    private static void OnRender(double deltaSeconds)
    {
        if (Width is 0 || Height is 0 || swapChain is null)
        {
            return;
        }

        CommandBuffer commandBuffer = Context.GraphicsQueue.CommandBuffer();

        commandBuffer.Transition(swapChain.Drawable, default, TextureLayout.Undefined, TextureLayout.ColorAttachment);

        if (renderer is not null)
        {
            renderer.Render(commandBuffer, swapChain.Drawable);
        }
        else
        {
            commandBuffer.BeginRenderPass([ColorAttachment.Clear(swapChain.Drawable, ClearColor)], null);
            commandBuffer.EndRenderPass();
        }

        Context.EndImGuiFrame(commandBuffer, ColorAttachment.Load(swapChain.Drawable));

        commandBuffer.Transition(swapChain.Drawable, default, TextureLayout.ColorAttachment, TextureLayout.Present);

        commandBuffer.Submit().Wait();

        swapChain.Present();
    }

    private static void OnFramebufferResize(Vector2D<int> size)
    {
        if (Width is 0 || Height is 0 || swapChain is null)
        {
            return;
        }

        Context.GraphicsQueue.Timeline.Signal().Wait();

        swapChain.Resize(Width, Height);
        renderer?.Resize(Width, Height);
    }

    private static void SwitchTutorial(int index)
    {
        Context.GraphicsQueue.Timeline.Signal().Wait();

        renderer?.Dispose();
        renderer = null;
        unsupportedMessage = null;
        activeIndex = index;

        try
        {
            renderer = Tutorials[index].Create();
        }
        catch (PlatformNotSupportedException exception)
        {
            unsupportedMessage = exception.Message;
        }
    }

    private static void DrawOverlay()
    {
        ImGui.SetNextWindowPos(new(10.0f, 10.0f), ImGuiCond.Always, Vector2.Zero);
        ImGui.SetNextWindowBgAlpha(0.35f);

        if (ImGui.Begin("Overlay", ImGuiWindowFlags.NoMove | ImGuiWindowFlags.AlwaysAutoResize | ImGuiWindowFlags.NoSavedSettings | ImGuiWindowFlags.NoFocusOnAppearing | ImGuiWindowFlags.NoDocking | ImGuiWindowFlags.NoDecoration | ImGuiWindowFlags.NoInputs))
        {
            ImGui.Text(Context.Capabilities.DeviceName);
            ImGui.Text($"Backend: {Context.GraphicsApi}  |  {Width}x{Height}");
            ImGui.Text($"FPS: {ImGui.GetIO().Framerate:F1}");
        }

        ImGui.End();
    }

    private static void DrawTutorials()
    {
        ImGui.SetNextWindowPos(new(ImGui.GetIO().DisplaySize.X - 10.0f, 10.0f), ImGuiCond.Always, new(1.0f, 0.0f));
        ImGui.SetNextWindowSizeConstraints(new(220.0f, 0.0f), new(340.0f, float.MaxValue));

        if (ImGui.Begin("Tutorials", ImGuiWindowFlags.AlwaysAutoResize | ImGuiWindowFlags.NoMove | ImGuiWindowFlags.NoSavedSettings))
        {
            string? currentCategory = null;
            for (int i = 0; i < Tutorials.Length; i++)
            {
                if (!string.Equals(currentCategory, Tutorials[i].Category, StringComparison.Ordinal))
                {
                    currentCategory = Tutorials[i].Category;
                    ImGui.SeparatorText(currentCategory);
                }

                if (ImGui.Selectable($"{i + 1,2}. {Tutorials[i].Name}", activeIndex == i))
                {
                    pendingIndex = i;
                }
            }

            if (unsupportedMessage is not null)
            {
                ImGui.Separator();
                ImGui.PushStyleColor(ImGuiCol.Text, new Vector4(1.0f, 0.68f, 0.3f, 1.0f));
                ImGui.TextWrapped(unsupportedMessage);
                ImGui.PopStyleColor();
            }
        }

        ImGui.End();
    }
}

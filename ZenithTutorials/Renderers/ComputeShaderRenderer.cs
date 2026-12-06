using System.Runtime.InteropServices;
using Zenith.NET;
using Zenith.NET.Extensions.Upscaling;
using Buffer = Zenith.NET.Buffer;

namespace ZenithTutorials.Renderers;

internal unsafe class ComputeShaderRenderer : Renderer
{
    private readonly Buffer constantBuffer;
    private readonly ComputePipeline pipeline;

    private uint width;
    private uint height;
    private Texture outputTexture = null!;
    private float elapsedSeconds;

    public ComputeShaderRenderer()
    {
        constantBuffer = App.CreateConstantBuffer<Constants>();

        using Shader computeShader = App.LoadShader("ComputeShader.slang", "MainCS");

        pipeline = App.Context.CreateComputePipeline(new() { ComputeShader = computeShader });

        Resize(App.PhysicalWidth, App.PhysicalHeight);
    }

    public override Texture Output => outputTexture;

    public override void Update(double deltaSeconds)
    {
        elapsedSeconds += (float)deltaSeconds;
    }

    public override FrameGenerationSwapChainArgs? Render(CommandBuffer commandBuffer, Texture drawable, double deltaSeconds)
    {
        commandBuffer.BeginDebugEvent("Compute Shader");

        Constants constants = new()
        {
            Width = width,
            Height = height,
            Time = elapsedSeconds,
            Output = outputTexture.StorageHandle
        };

        constantBuffer.Upload(0, new()
        {
            Pointer = (nint)(&constants),
            SizeInBytes = (uint)sizeof(Constants)
        });

        ThreadGroup group = pipeline.Desc.ComputeShader.Desc.ThreadGroup;

        commandBuffer.Transition(outputTexture, default, TextureLayout.Undefined, TextureLayout.Storage);

        commandBuffer.SetPipeline(pipeline);
        commandBuffer.SetConstantBuffer(constantBuffer, 0);
        commandBuffer.Dispatch((width + group.X - 1) / group.X, (height + group.Y - 1) / group.Y, 1);

        commandBuffer.Transition(outputTexture, default, TextureLayout.Storage, TextureLayout.Sampled);

        commandBuffer.EndDebugEvent();

        return null;
    }

    public override void Resize(uint targetWidth, uint targetHeight)
    {
        if (width == targetWidth && height == targetHeight)
        {
            return;
        }

        DestroyResources();
        CreateResources(targetWidth, targetHeight);
    }

    protected override void Destroy()
    {
        DestroyResources();

        pipeline?.Dispose();
        constantBuffer?.Dispose();
    }

    private void CreateResources(uint targetWidth, uint targetHeight)
    {
        width = targetWidth;
        height = targetHeight;

        outputTexture = App.Context.CreateTexture(TextureDesc.Texture2D(PixelFormat.R16G16B16A16Float, targetWidth, targetHeight, 1, SampleCount.Count1) with
        {
            Usages = TextureUsages.Sampled | TextureUsages.Storage
        });
    }

    private void DestroyResources()
    {
        outputTexture?.Dispose();
        outputTexture = null!;

        width = 0;
        height = 0;
    }
}

[StructLayout(LayoutKind.Explicit, Size = 32)]
file struct Constants
{
    [FieldOffset(0)]
    public uint Width;

    [FieldOffset(4)]
    public uint Height;

    [FieldOffset(8)]
    public float Time;

    [FieldOffset(16)]
    public ResourceHandle Output;
}

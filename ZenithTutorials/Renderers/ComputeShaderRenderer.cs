namespace ZenithTutorials.Renderers;

internal unsafe class ComputeShaderRenderer : Renderer
{
    private readonly Buffer constantBuffer;
    private readonly ComputePipeline pipeline;

    private Texture? outputTexture;
    private float elapsedSeconds;

    public ComputeShaderRenderer()
    {
        constantBuffer = App.LoadBuffer([new Constants()], BufferUsages.Constant);

        using Shader computeShader = App.LoadShader("ComputeShader.slang", "CSMain");

        pipeline = App.Context.CreateComputePipeline(new() { ComputeShader = computeShader });
    }

    public override void Update(double deltaSeconds)
    {
        elapsedSeconds += (float)deltaSeconds;
    }

    public override void Render(CommandBuffer commandBuffer, Texture drawable)
    {
        bool isFirstFrame = outputTexture is null;

        if (outputTexture is null)
        {
            outputTexture = App.Context.CreateTexture(new()
            {
                Type = TextureType.Texture2D,
                Format = PixelFormat.R16G16B16A16Float,
                Width = App.Width,
                Height = App.Height,
                Depth = 1,
                MipLevels = 1,
                ArrayLayers = 1,
                SampleCount = SampleCount.Count1,
                Usages = TextureUsages.Sampled | TextureUsages.Storage
            });
        }

        Constants constants = new()
        {
            Width = App.Width,
            Height = App.Height,
            Time = elapsedSeconds,
            Output = outputTexture.StorageHandle
        };

        constantBuffer.Upload(0, new()
        {
            Pointer = (nint)(&constants),
            SizeInBytes = (uint)sizeof(Constants)
        });

        ThreadGroup group = pipeline.Desc.ComputeShader.Desc.ThreadGroup;

        commandBuffer.Transition(outputTexture, default, isFirstFrame ? TextureLayout.Undefined : TextureLayout.Sampled, TextureLayout.Storage);

        commandBuffer.SetPipeline(pipeline);
        commandBuffer.SetConstantBuffer(constantBuffer, 0);
        commandBuffer.Dispatch((App.Width + group.X - 1) / group.X, (App.Height + group.Y - 1) / group.Y, 1);

        commandBuffer.Transition(outputTexture, default, TextureLayout.Storage, TextureLayout.Sampled);

        App.PresentTexture(commandBuffer, drawable, outputTexture, true);
    }

    public override void Resize(uint width, uint height)
    {
        DestroyOutputTexture();
    }

    protected override void Destroy()
    {
        DestroyOutputTexture();

        pipeline?.Dispose();
        constantBuffer?.Dispose();
    }

    private void DestroyOutputTexture()
    {
        outputTexture?.Dispose();
        outputTexture = null;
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

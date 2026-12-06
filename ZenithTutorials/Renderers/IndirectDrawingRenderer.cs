using System.Numerics;
using System.Runtime.InteropServices;
using Zenith.NET;
using Zenith.NET.Extensions.Upscaling;
using ZenithTutorials.Helpers;
using Buffer = Zenith.NET.Buffer;

namespace ZenithTutorials.Renderers;

internal unsafe class IndirectDrawingRenderer : Renderer
{
    private const uint GridSize = 8;

    private static readonly Vector3 LowColor = new(0.03f, 0.12f, 0.48f);
    private static readonly Vector3 MidColor = new(0.02f, 0.52f, 0.66f);
    private static readonly Vector3 HighColor = new(0.90f, 0.46f, 0.08f);

    private readonly Instance[] instances = new Instance[GridSize * GridSize];
    private readonly Buffer vertexBuffer;
    private readonly Buffer indexBuffer;
    private readonly Buffer indirectBuffer;
    private readonly Buffer instanceBuffer;
    private readonly Buffer constantBuffer;
    private readonly GraphicsPipeline pipeline;

    private uint width;
    private uint height;
    private Texture depthStencil = null!;
    private float elapsedSeconds = 0.4f;

    public IndirectDrawingRenderer()
    {
        (GeometryHelper.BoxVertex[] vertices, uint[] indices) = GeometryHelper.CreateRoundedBox(5, new(0.43f, 0.50f, 0.43f), 0.052f);

        IndirectDrawIndexedArgs arguments = new()
        {
            IndexCount = (uint)indices.Length,
            InstanceCount = GridSize * GridSize
        };

        vertexBuffer = App.CreateBuffer(vertices, BufferUsages.Vertex);
        indexBuffer = App.CreateBuffer(indices, BufferUsages.Index);
        indirectBuffer = App.CreateBuffer([arguments], BufferUsages.Indirect);
        instanceBuffer = App.Context.CreateBuffer(new()
        {
            SizeInBytes = (uint)(sizeof(Instance) * instances.Length),
            StrideInBytes = (uint)sizeof(Instance),
            Usages = BufferUsages.StorageReadOnly,
            Residency = MemoryResidency.CpuWriteOnly
        });
        constantBuffer = App.CreateConstantBuffer<Constants>();

        InputLayout inputLayout = new();
        inputLayout.Add(new() { Format = ElementFormat.Float3, Semantic = ElementSemantic.Position });
        inputLayout.Add(new() { Format = ElementFormat.Float3, Semantic = ElementSemantic.Normal });

        using Shader vertexShader = App.LoadShader("IndirectDrawing.slang", "MainVS");
        using Shader fragmentShader = App.LoadShader("IndirectDrawing.slang", "MainFS");

        pipeline = App.Context.CreateGraphicsPipeline(new()
        {
            VertexShader = vertexShader,
            FragmentShader = fragmentShader,
            InputLayouts = [inputLayout],
            PrimitiveTopology = PrimitiveTopology.TriangleList,
            AttachmentFormats = new()
            {
                ColorFormats = [App.ColorFormat],
                DepthStencilFormat = PixelFormat.D32Float,
                SampleCount = SampleCount.Count1
            },
            RenderState = new()
            {
                Rasterizer = RasterizerState.CullBack(),
                DepthStencil = DepthStencilState.DepthReadWrite(),
                Blend = BlendState.Opaque()
            }
        });

        Resize(App.PhysicalWidth, App.PhysicalHeight);
    }

    public override void Update(double deltaSeconds)
    {
        elapsedSeconds += (float)deltaSeconds;
    }

    public override FrameGenerationSwapChainArgs? Render(CommandBuffer commandBuffer, Texture drawable, double deltaSeconds)
    {
        commandBuffer.BeginDebugEvent("Indirect Drawing");

        fixed (Instance* pointer = instances)
        {
            for (uint i = 0; i < GridSize * GridSize; i++)
            {
                uint x = i % GridSize;
                uint z = i / GridSize;
                float offsetX = (x - ((GridSize - 1) * 0.5f)) * 0.96f;
                float offsetZ = (z - ((GridSize - 1) * 0.5f)) * 0.96f;
                float radialDist = MathF.Sqrt((offsetX * offsetX) + (offsetZ * offsetZ));
                float wave = MathF.Sin((radialDist * 0.85f) - (elapsedSeconds * 2.1f));
                float heightFactor = (wave * 0.5f) + 0.5f;

                Vector3 color = heightFactor < 0.5f ? Vector3.Lerp(LowColor, MidColor, heightFactor * 2.0f) : Vector3.Lerp(MidColor, HighColor, (heightFactor - 0.5f) * 2.0f);

                pointer[i] = new()
                {
                    Model = Matrix4x4.CreateTranslation(offsetX, wave * 0.65f, offsetZ),
                    Color = new(color, heightFactor)
                };
            }

            instanceBuffer.Upload(0, new()
            {
                Pointer = (nint)pointer,
                SizeInBytes = (uint)(sizeof(Instance) * instances.Length)
            });
        }

        float cameraAngle = 0.78f + (elapsedSeconds * 0.16f);
        Vector3 cameraPosition = new(9.8f * MathF.Cos(cameraAngle), 6.5f, 9.8f * MathF.Sin(cameraAngle));
        Matrix4x4 view = Matrix4x4.CreateLookAt(cameraPosition, new(0.0f, -0.15f, 0.0f), Vector3.UnitY);
        Matrix4x4 projection = Matrix4x4.CreatePerspectiveFieldOfView(float.DegreesToRadians(42.0f), App.AspectRatio, 0.1f, 100.0f);

        Constants constants = new()
        {
            ViewProjection = view * projection,
            CameraPosition = cameraPosition,
            Instances = instanceBuffer.StorageReadOnlyHandle
        };

        constantBuffer.Upload(0, new()
        {
            Pointer = (nint)(&constants),
            SizeInBytes = (uint)sizeof(Constants)
        });

        commandBuffer.Transition(depthStencil, default, TextureLayout.Undefined, TextureLayout.DepthStencilAttachment);

        commandBuffer.BeginRenderPass([ColorAttachment.Clear(drawable, App.ClearColor)], DepthStencilAttachment.Clear(depthStencil, 1.0f, 0));

        commandBuffer.SetPipeline(pipeline);
        commandBuffer.SetVertexBuffer(vertexBuffer, 0, 0);
        commandBuffer.SetIndexBuffer(indexBuffer, 0, IndexFormat.UInt32);
        commandBuffer.SetConstantBuffer(constantBuffer, 0);

        commandBuffer.DrawIndexedIndirect(indirectBuffer, 0, 1);

        commandBuffer.EndRenderPass();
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
        instanceBuffer?.Dispose();
        indirectBuffer?.Dispose();
        indexBuffer?.Dispose();
        vertexBuffer?.Dispose();
    }

    private void CreateResources(uint targetWidth, uint targetHeight)
    {
        width = targetWidth;
        height = targetHeight;

        depthStencil = App.Context.CreateTexture(TextureDesc.DepthStencilAttachment(PixelFormat.D32Float, targetWidth, targetHeight, SampleCount.Count1));
    }

    private void DestroyResources()
    {
        depthStencil?.Dispose();
        depthStencil = null!;

        width = 0;
        height = 0;
    }

    [StructLayout(LayoutKind.Explicit, Size = 80)]
    private struct Instance
    {
        [FieldOffset(0)]
        public Matrix4x4 Model;

        [FieldOffset(64)]
        public Vector4 Color;
    }
}

[StructLayout(LayoutKind.Explicit, Size = 96)]
file struct Constants
{
    [FieldOffset(0)]
    public Matrix4x4 ViewProjection;

    [FieldOffset(64)]
    public Vector3 CameraPosition;

    [FieldOffset(80)]
    public ResourceHandle Instances;
}

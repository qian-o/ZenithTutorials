using System.Numerics;
using System.Runtime.InteropServices;
using Zenith.NET;
using Zenith.NET.Extensions.Upscaling;
using ZenithTutorials.Helpers;
using Buffer = Zenith.NET.Buffer;

namespace ZenithTutorials.Renderers;

internal unsafe class SpinningCubeRenderer : Renderer
{
    private static readonly Vector3 CameraPosition = new(0.0f, 1.05f, 2.65f);

    private readonly Buffer vertexBuffer;
    private readonly Buffer indexBuffer;
    private readonly Buffer constantBuffer;
    private readonly GraphicsPipeline pipeline;
    private readonly uint indexCount;

    private uint width;
    private uint height;
    private Texture depthStencil = null!;
    private float elapsedSeconds;

    public SpinningCubeRenderer()
    {
        (GeometryHelper.BoxVertex[] vertices, uint[] indices) = GeometryHelper.CreateRoundedBox(8, new(0.62f), 0.072f);
        indexCount = (uint)indices.Length;

        vertexBuffer = App.CreateBuffer(vertices, BufferUsages.Vertex);
        indexBuffer = App.CreateBuffer(indices, BufferUsages.Index);
        constantBuffer = App.CreateConstantBuffer<Constants>();

        InputLayout inputLayout = new();
        inputLayout.Add(new() { Format = ElementFormat.Float3, Semantic = ElementSemantic.Position });
        inputLayout.Add(new() { Format = ElementFormat.Float3, Semantic = ElementSemantic.Normal });

        using Shader vertexShader = App.LoadShader("SpinningCube.slang", "MainVS");
        using Shader fragmentShader = App.LoadShader("SpinningCube.slang", "MainFS");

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
        commandBuffer.BeginDebugEvent("Spinning Cube");

        Constants constants = new()
        {
            Model = Matrix4x4.CreateRotationY(0.47f + (elapsedSeconds * 0.85f)) * Matrix4x4.CreateRotationX(0.25f + (elapsedSeconds * 0.45f)),
            View = Matrix4x4.CreateLookAt(CameraPosition, Vector3.Zero, Vector3.UnitY),
            Projection = Matrix4x4.CreatePerspectiveFieldOfView(float.DegreesToRadians(45.0f), App.AspectRatio, 0.1f, 100.0f),
            CameraPosition = CameraPosition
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

        commandBuffer.DrawIndexed(indexCount, 1, 0, 0, 0);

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
}

[StructLayout(LayoutKind.Explicit, Size = 208)]
file struct Constants
{
    [FieldOffset(0)]
    public Matrix4x4 Model;

    [FieldOffset(64)]
    public Matrix4x4 View;

    [FieldOffset(128)]
    public Matrix4x4 Projection;

    [FieldOffset(192)]
    public Vector3 CameraPosition;
}

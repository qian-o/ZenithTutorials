using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using Hexa.NET.ImGui;
using Zenith.NET;
using Zenith.NET.Extensions.Upscaling;
using ZenithTutorials.Helpers;
using Buffer = Zenith.NET.Buffer;

namespace ZenithTutorials.Renderers;

internal unsafe class FrameGenerationRenderer : Renderer
{
    private const uint InstanceCount = 7;

    private readonly Instance[] instances = new Instance[InstanceCount];
    private readonly Matrix4x4[] previousModels = new Matrix4x4[InstanceCount];
    private readonly Buffer vertexBuffer;
    private readonly Buffer indexBuffer;
    private readonly Buffer instanceBuffer;
    private readonly Buffer constantBuffer;
    private readonly GraphicsPipeline pipeline;
    private readonly uint indexCount;

    private uint width;
    private uint height;
    private Texture colorTexture = null!;
    private Texture motionVectorsTexture = null!;
    private Texture depthTexture = null!;
    private Matrix4x4 previousViewProjection = Matrix4x4.Identity;
    private float elapsedSeconds;
    private float motionSpeed = 1.0f;
    private uint frameIndex;
    private bool isFrameGenerationEnabled = true;
    private bool isPaused;
    private bool hasPendingReset;

    public FrameGenerationRenderer()
    {
        if (!App.Context.Capabilities.FrameGenerationSupported)
        {
            throw new PlatformNotSupportedException("Frame Generation is not supported by the selected device.");
        }

        (GeometryHelper.BoxVertex[] vertices, uint[] indices) = GeometryHelper.CreateRoundedBox(7, new(0.5f), 0.058f);
        indexCount = (uint)indices.Length;

        vertexBuffer = App.CreateBuffer<GeometryHelper.BoxVertex>(vertices, BufferUsages.Vertex);
        indexBuffer = App.CreateBuffer<uint>(indices, BufferUsages.Index);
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

        using Shader vertexShader = App.LoadShader("FrameGeneration.slang", "MainVS");
        using Shader fragmentShader = App.LoadShader("FrameGeneration.slang", "MainFS");

        pipeline = App.Context.CreateGraphicsPipeline(new()
        {
            VertexShader = vertexShader,
            FragmentShader = fragmentShader,
            InputLayouts = [inputLayout],
            PrimitiveTopology = PrimitiveTopology.TriangleList,
            AttachmentFormats = new()
            {
                ColorFormats = [App.ColorFormat, PixelFormat.R16G16Float],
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

    public override bool HasSettings => true;

    public override bool IsFrameGenerationEnabled => isFrameGenerationEnabled;

    public override Texture Output => colorTexture;

    public override void Update(double deltaSeconds)
    {
        if (!isPaused)
        {
            elapsedSeconds += Math.Max((float)deltaSeconds, 0.0001f) * motionSpeed;
        }
    }

    public override void DrawSettings()
    {
        if (ImGui.Checkbox("Frame Generation", ref isFrameGenerationEnabled))
        {
            hasPendingReset = true;
        }

        ImGui.Checkbox("Pause", ref isPaused);
        ImGui.SliderFloat("Motion Speed", ref motionSpeed, 0.2f, 3.0f);
    }

    public override FrameGenerationSwapChainArgs? Render(CommandBuffer commandBuffer, Texture drawable, double deltaSeconds)
    {
        commandBuffer.BeginDebugEvent("Frame Generation Scene");

        bool reset = frameIndex is 0 || hasPendingReset;
        hasPendingReset = false;

        Vector3 cameraPosition = new(0.0f, 3.9f, 7.6f);
        Matrix4x4 view = Matrix4x4.CreateLookAt(cameraPosition, new(0.0f, 0.65f, 0.0f), Vector3.UnitY);
        Matrix4x4 projection = Matrix4x4.CreatePerspectiveFieldOfView(float.DegreesToRadians(45.0f), App.AspectRatio, 0.1f, 100.0f);
        Matrix4x4 viewProjection = view * projection;

        if (reset)
        {
            previousViewProjection = viewProjection;
        }

        ShadowCasters shadowCasters = UpdateInstances(reset);

        Constants constants = new()
        {
            ViewProjection = viewProjection,
            PreviousViewProjection = previousViewProjection,
            ShadowCasters = shadowCasters,
            CameraPosition = cameraPosition,
            Instances = instanceBuffer.StorageReadOnlyHandle
        };

        constantBuffer.Upload(0, new()
        {
            Pointer = (nint)(&constants),
            SizeInBytes = (uint)sizeof(Constants)
        });

        commandBuffer.Transition(colorTexture, default, TextureLayout.Undefined, TextureLayout.ColorAttachment);
        commandBuffer.Transition(motionVectorsTexture, default, TextureLayout.Undefined, TextureLayout.ColorAttachment);
        commandBuffer.Transition(depthTexture, default, TextureLayout.Undefined, TextureLayout.DepthStencilAttachment);

        commandBuffer.BeginRenderPass(
        [
            ColorAttachment.Clear(colorTexture, new(0.15f, 0.18f, 0.25f, 1.0f)),
            ColorAttachment.Clear(motionVectorsTexture, Vector4.Zero)
        ], DepthStencilAttachment.Clear(depthTexture, 1.0f, 0));

        commandBuffer.SetPipeline(pipeline);
        commandBuffer.SetVertexBuffer(vertexBuffer, 0, 0);
        commandBuffer.SetIndexBuffer(indexBuffer, 0, IndexFormat.UInt32);
        commandBuffer.SetConstantBuffer(constantBuffer, 0);

        commandBuffer.DrawIndexed(indexCount, InstanceCount, 0, 0, 0);

        commandBuffer.EndRenderPass();

        commandBuffer.Transition(colorTexture, default, TextureLayout.ColorAttachment, TextureLayout.Sampled);
        commandBuffer.Transition(motionVectorsTexture, default, TextureLayout.ColorAttachment, TextureLayout.Sampled);
        commandBuffer.Transition(depthTexture, default, TextureLayout.DepthStencilAttachment, TextureLayout.Sampled);

        commandBuffer.EndDebugEvent();

        previousViewProjection = viewProjection;
        frameIndex++;

        if (!isFrameGenerationEnabled)
        {
            return null;
        }

        return new()
        {
            Depth = depthTexture,
            MotionVectors = motionVectorsTexture,
            Hudless = colorTexture,
            JitterOffset = Vector2.Zero,
            View = view,
            Projection = projection,
            DeltaTimeInSeconds = Math.Max((float)deltaSeconds, 0.0001f),
            Reset = reset
        };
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
        indexBuffer?.Dispose();
        vertexBuffer?.Dispose();
    }

    private ShadowCasters UpdateInstances(bool reset)
    {
        Vector3[] blockColors =
        [
            new(0.84f, 0.48f, 0.08f),
            new(0.05f, 0.56f, 0.76f),
            new(0.76f, 0.12f, 0.18f),
            new(0.08f, 0.30f, 0.78f),
            new(0.06f, 0.56f, 0.36f),
            new(0.46f, 0.20f, 0.78f)
        ];

        Matrix4x4 stageModel = Matrix4x4.CreateScale(48.0f, 0.2f, 48.0f) * Matrix4x4.CreateTranslation(0.0f, -0.1f, 0.0f);
        instances[0] = new()
        {
            Model = stageModel,
            PreviousModel = reset ? stageModel : previousModels[0],
            ColorAndKind = new(0.22f, 0.26f, 0.34f, 1.0f)
        };
        previousModels[0] = stageModel;

        ShadowCasters casters = default;
        Span<Vector4> casterSpan = casters;

        for (int i = 0; i < blockColors.Length; i++)
        {
            float t = (float)i / blockColors.Length;
            float angle = (elapsedSeconds * 1.15f) + (t * MathF.Tau);
            const float radius = 2.55f;
            float x = MathF.Cos(angle) * radius;
            float z = MathF.Sin(angle) * radius;
            float y = 0.56f + (MathF.Sin((elapsedSeconds * 2.0f) + (t * MathF.Tau * 2.0f)) * 0.12f);

            Matrix4x4 model = Matrix4x4.CreateScale(0.78f) * Matrix4x4.CreateRotationZ(0.24f) * Matrix4x4.CreateRotationY(-angle) * Matrix4x4.CreateTranslation(x, y, z);

            int slot = i + 1;
            instances[slot] = new()
            {
                Model = model,
                PreviousModel = reset ? model : previousModels[slot],
                ColorAndKind = new(blockColors[i], 0.0f)
            };
            previousModels[slot] = model;
            casterSpan[i] = new(x, y, z, 0.48f);
        }

        fixed (Instance* pointer = instances)
        {
            instanceBuffer.Upload(0, new()
            {
                Pointer = (nint)pointer,
                SizeInBytes = (uint)(sizeof(Instance) * instances.Length)
            });
        }

        return casters;
    }

    private void CreateResources(uint targetWidth, uint targetHeight)
    {
        width = targetWidth;
        height = targetHeight;

        colorTexture = CreateColorTarget(App.ColorFormat, targetWidth, targetHeight);
        motionVectorsTexture = CreateColorTarget(PixelFormat.R16G16Float, targetWidth, targetHeight);
        depthTexture = CreateDepthTarget(targetWidth, targetHeight);

        frameIndex = 0;
        hasPendingReset = false;
    }

    private void DestroyResources()
    {
        depthTexture?.Dispose();
        depthTexture = null!;
        motionVectorsTexture?.Dispose();
        motionVectorsTexture = null!;
        colorTexture?.Dispose();
        colorTexture = null!;

        width = 0;
        height = 0;
        frameIndex = 0;
        hasPendingReset = false;
    }

    private static Texture CreateColorTarget(PixelFormat format, uint width, uint height)
    {
        TextureDesc desc = TextureDesc.ColorAttachment(format, width, height, 1, SampleCount.Count1);

        return App.Context.CreateTexture(desc with
        {
            Usages = desc.Usages | TextureUsages.UpscalingInput
        });
    }

    private static Texture CreateDepthTarget(uint width, uint height)
    {
        TextureDesc desc = TextureDesc.DepthStencilAttachment(PixelFormat.D32Float, width, height, SampleCount.Count1);

        return App.Context.CreateTexture(desc with
        {
            Usages = desc.Usages | TextureUsages.UpscalingInput
        });
    }

    [StructLayout(LayoutKind.Explicit, Size = 144)]
    private struct Instance
    {
        [FieldOffset(0)]
        public Matrix4x4 Model;

        [FieldOffset(64)]
        public Matrix4x4 PreviousModel;

        [FieldOffset(128)]
        public Vector4 ColorAndKind;
    }

    [InlineArray(6)]
    private struct ShadowCasters
    {
        public Vector4 Element;
    }

    [StructLayout(LayoutKind.Explicit, Size = 256)]
    private struct Constants
    {
        [FieldOffset(0)]
        public Matrix4x4 ViewProjection;

        [FieldOffset(64)]
        public Matrix4x4 PreviousViewProjection;

        [FieldOffset(128)]
        public ShadowCasters ShadowCasters;

        [FieldOffset(224)]
        public Vector3 CameraPosition;

        [FieldOffset(240)]
        public ResourceHandle Instances;
    }
}

using Hexa.NET.ImGui;
using Zenith.NET.Extensions.Upscaling;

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

    private FrameGeneration? frameGeneration;
    private Texture? colorTexture;
    private Texture? motionVectorsTexture;
    private Texture? depthTexture;
    private Matrix4x4 previousViewProjection = Matrix4x4.Identity;
    private float elapsedSeconds;
    private float deltaSeconds = 1.0f / 60.0f;
    private float motionSpeed = 1.0f;
    private uint frameIndex;
    private bool showGeneratedFrame = true;
    private bool isPaused;

    public FrameGenerationRenderer()
    {
        App.Context.InitializeUpscaling();

        if (!App.Context.Capabilities.FrameGenerationSupported)
        {
            throw new PlatformNotSupportedException("Frame Generation is not supported by the selected device.");
        }

        (GeometryHelper.BoxVertex[] vertices, uint[] indices) = GeometryHelper.CreateRoundedBox(7, new(0.5f), 0.058f);
        indexCount = (uint)indices.Length;

        vertexBuffer = App.LoadBuffer(vertices, BufferUsages.Vertex);
        indexBuffer = App.LoadBuffer(indices, BufferUsages.Index);
        instanceBuffer = App.LoadBuffer(instances, BufferUsages.StorageReadOnly);
        constantBuffer = App.LoadBuffer([new Constants()], BufferUsages.Constant);

        InputLayout inputLayout = new();
        inputLayout.Add(new() { Format = ElementFormat.Float3, Semantic = ElementSemantic.Position });
        inputLayout.Add(new() { Format = ElementFormat.Float3, Semantic = ElementSemantic.Normal });

        using Shader vertexShader = App.LoadShader("FrameGeneration.slang", "VSMain");
        using Shader fragmentShader = App.LoadShader("FrameGeneration.slang", "FSMain");

        pipeline = App.Context.CreateGraphicsPipeline(new()
        {
            VertexShader = vertexShader,
            FragmentShader = fragmentShader,
            InputLayouts = [inputLayout],
            PrimitiveTopology = PrimitiveTopology.TriangleList,
            AttachmentFormats = new()
            {
                ColorFormats = [PixelFormat.R16G16B16A16Float, PixelFormat.R16G16Float],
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
    }

    public override void Update(double deltaSeconds)
    {
        this.deltaSeconds = Math.Max((float)deltaSeconds, 1e-4f);

        if (!isPaused)
        {
            elapsedSeconds += this.deltaSeconds * motionSpeed;
        }
    }

    public override void DrawUI()
    {
        ImGui.SetNextWindowPos(new(10.0f, 92.0f), ImGuiCond.Always, Vector2.Zero);

        if (ImGui.Begin("Frame Generation", ImGuiWindowFlags.AlwaysAutoResize | ImGuiWindowFlags.NoMove | ImGuiWindowFlags.NoSavedSettings))
        {
            ImGui.Checkbox("Show Generated Frame", ref showGeneratedFrame);
            ImGui.Checkbox("Pause Motion", ref isPaused);
            ImGui.SliderFloat("Motion Speed", ref motionSpeed, 0.2f, 3.0f);
        }

        ImGui.End();
    }

    public override void Render(CommandBuffer commandBuffer, Texture drawable)
    {
        bool reset = frameIndex is 0;

        if (frameGeneration is null)
        {
            FrameGenerationDesc desc = new()
            {
                Format = PixelFormat.R16G16B16A16Float,
                RenderWidth = App.Width,
                RenderHeight = App.Height,
                OutputWidth = App.Width,
                OutputHeight = App.Height
            };

            frameGeneration = App.Context.CreateFrameGeneration(desc);
            colorTexture = CreateRenderTarget(PixelFormat.R16G16B16A16Float, App.Width, App.Height, TextureUsages.ColorAttachment | TextureUsages.UpscalingInput);
            motionVectorsTexture = CreateRenderTarget(PixelFormat.R16G16Float, App.Width, App.Height, TextureUsages.ColorAttachment | TextureUsages.UpscalingInput);
            depthTexture = CreateRenderTarget(PixelFormat.D32Float, App.Width, App.Height, TextureUsages.DepthStencilAttachment | TextureUsages.UpscalingInput);
            reset = true;
        }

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

        TextureLayout previousLayout = reset ? TextureLayout.Undefined : TextureLayout.Sampled;
        commandBuffer.Transition(colorTexture!, default, previousLayout, TextureLayout.ColorAttachment);
        commandBuffer.Transition(motionVectorsTexture!, default, previousLayout, TextureLayout.ColorAttachment);
        commandBuffer.Transition(depthTexture!, default, previousLayout, TextureLayout.DepthStencilAttachment);

        commandBuffer.BeginRenderPass(
        [
            ColorAttachment.Clear(colorTexture!, new(0.15f, 0.18f, 0.25f, 1.0f)),
            ColorAttachment.Clear(motionVectorsTexture!, Vector4.Zero)
        ], DepthStencilAttachment.Clear(depthTexture!, 1.0f, 0));

        commandBuffer.SetPipeline(pipeline);
        commandBuffer.SetVertexBuffer(vertexBuffer, 0, 0);
        commandBuffer.SetIndexBuffer(indexBuffer, 0, IndexFormat.UInt32);
        commandBuffer.SetConstantBuffer(constantBuffer, 0);

        commandBuffer.DrawIndexed(indexCount, InstanceCount, 0, 0, 0);

        commandBuffer.EndRenderPass();

        commandBuffer.Transition(colorTexture!, default, TextureLayout.ColorAttachment, TextureLayout.Sampled);
        commandBuffer.Transition(motionVectorsTexture!, default, TextureLayout.ColorAttachment, TextureLayout.Sampled);
        commandBuffer.Transition(depthTexture!, default, TextureLayout.DepthStencilAttachment, TextureLayout.Sampled);

        frameGeneration.Dispatch(commandBuffer, new()
        {
            Color = colorTexture!,
            Depth = depthTexture!,
            MotionVectors = motionVectorsTexture!,
            JitterOffset = Vector2.Zero,
            View = view,
            Projection = projection,
            DeltaTimeInSeconds = deltaSeconds,
            Reset = reset
        });

        App.PresentTexture(commandBuffer, drawable, reset || !showGeneratedFrame ? colorTexture! : frameGeneration.Output, true);

        previousViewProjection = viewProjection;
        frameIndex++;
    }

    public override void Resize(uint width, uint height)
    {
        DestroyUpscalingResources();
        frameIndex = 0;
    }

    protected override void Destroy()
    {
        DestroyUpscalingResources();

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
            float radius = 2.55f;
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

    private void DestroyUpscalingResources()
    {
        depthTexture?.Dispose();
        depthTexture = null;

        motionVectorsTexture?.Dispose();
        motionVectorsTexture = null;

        colorTexture?.Dispose();
        colorTexture = null;

        frameGeneration?.Dispose();
        frameGeneration = null;
    }

    private static Texture CreateRenderTarget(PixelFormat format, uint width, uint height, TextureUsages usages)
    {
        return App.Context.CreateTexture(new()
        {
            Type = TextureType.Texture2D,
            Format = format,
            Width = width,
            Height = height,
            Depth = 1,
            MipLevels = 1,
            ArrayLayers = 1,
            SampleCount = SampleCount.Count1,
            Usages = usages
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
        private Vector4 element0;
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

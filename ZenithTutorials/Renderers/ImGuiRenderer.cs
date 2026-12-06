using System.Numerics;
using Hexa.NET.ImGui;
using Zenith.NET;
using Zenith.NET.Extensions.ImGui;
using Zenith.NET.Extensions.Upscaling;

namespace ZenithTutorials.Renderers;

internal unsafe class ImGuiRenderer : Renderer
{
    private const int CurveSampleCount = 360;
    private const int FrameHistoryLength = 90;
    private const float InitialFrameTimeInMilliseconds = 16.67f;

    private readonly Texture texture;
    private readonly Vector2[] curvePoints = new Vector2[CurveSampleCount];
    private readonly float[] frameTimesInMilliseconds = new float[FrameHistoryLength];

    private Vector3 clearColor = new(0.04f, 0.052f, 0.075f);
    private Vector3 accentColor = new(0.30f, 0.78f, 0.98f);
    private float elapsedSeconds;
    private float speed = 1.0f;
    private float previewWidth = 200.0f;
    private float frameTimeInMilliseconds = InitialFrameTimeInMilliseconds;
    private int frequencyX = 3;
    private int frequencyY = 4;
    private int frameTimeIndex;
    private bool isPaused;

    public ImGuiRenderer()
    {
        texture = App.LoadTexture("shoko.png", generateMipmaps: false);
        Array.Fill(frameTimesInMilliseconds, InitialFrameTimeInMilliseconds);
    }

    public override void Update(double deltaSeconds)
    {
        float clampedDeltaSeconds = Math.Max((float)deltaSeconds, 0.0001f);
        frameTimeInMilliseconds = clampedDeltaSeconds * 1000.0f;
        frameTimesInMilliseconds[frameTimeIndex] = frameTimeInMilliseconds;
        frameTimeIndex = (frameTimeIndex + 1) % frameTimesInMilliseconds.Length;

        if (!isPaused)
        {
            elapsedSeconds += clampedDeltaSeconds * speed;
        }
    }

    public override void DrawUI()
    {
        DrawHarmonograph();

        ImGui.SetNextWindowPos(new(10.0f, 84.0f), ImGuiCond.Once);

        if (ImGui.Begin("ImGui Showcase", ImGuiWindowFlags.AlwaysAutoResize))
        {
            ImGui.SeparatorText("Harmonograph");
            ImGui.ColorEdit3("Accent", ref accentColor);
            ImGui.ColorEdit3("Backdrop", ref clearColor);
            ImGui.SliderInt("Frequency X", ref frequencyX, 1, 7);
            ImGui.SliderInt("Frequency Y", ref frequencyY, 1, 7);
            ImGui.SliderFloat("Speed", ref speed, 0.2f, 3.0f);
            ImGui.Checkbox("Pause", ref isPaused);

            ImGui.SeparatorText("Frame Timing");
            fixed (float* pointer = frameTimesInMilliseconds)
            {
                ImGui.PlotLines("Frame ms", pointer, frameTimesInMilliseconds.Length, frameTimeIndex, $"{frameTimeInMilliseconds:F2} ms", 0.0f, 33.3f, new Vector2(220.0f, 44.0f));
            }

            ImGui.SeparatorText("Texture Binding");
            ImGui.SliderFloat("Preview Width", ref previewWidth, 120.0f, 260.0f);

            float previewHeight = previewWidth * texture.Desc.Height / texture.Desc.Width;
            ImGui.Image(texture.ImGuiBinding, new(previewWidth, previewHeight));
            ImGui.GetWindowDrawList().AddRect(ImGui.GetItemRectMin(), ImGui.GetItemRectMax(), ImGui.ColorConvertFloat4ToU32(new(0.32f, 0.44f, 0.62f, 0.75f)));
        }

        ImGui.End();
    }

    public override FrameGenerationSwapChainArgs? Render(CommandBuffer commandBuffer, Texture drawable, double deltaSeconds)
    {
        commandBuffer.BeginDebugEvent("ImGui Backdrop");
        commandBuffer.BeginRenderPass([ColorAttachment.Clear(drawable, new(clearColor, 1.0f))], null);
        commandBuffer.EndRenderPass();
        commandBuffer.EndDebugEvent();

        return null;
    }

    protected override void Destroy()
    {
        texture?.Dispose();
    }

    private void DrawHarmonograph()
    {
        ImDrawListPtr drawList = ImGui.GetBackgroundDrawList();
        float width = App.LogicalWidth;
        float height = App.LogicalHeight;

        const float GridSpacing = 36.0f;
        uint gridColor = ImGui.ColorConvertFloat4ToU32(new(0.45f, 0.60f, 0.85f, 0.06f));
        for (float x = GridSpacing; x < width; x += GridSpacing)
        {
            drawList.AddLine(new(x, 0.0f), new(x, height), gridColor);
        }

        for (float y = GridSpacing; y < height; y += GridSpacing)
        {
            drawList.AddLine(new(0.0f, y), new(width, y), gridColor);
        }

        Vector2 center = new(width * 0.56f, height * 0.52f);
        float dialRadius = MathF.Min(width, height) * 0.34f;
        float curveScale = dialRadius * 0.78f;

        drawList.AddCircleFilled(center, dialRadius, ImGui.ColorConvertFloat4ToU32(new(0.06f, 0.085f, 0.13f, 0.82f)), 96);
        drawList.AddCircle(center, dialRadius, ImGui.ColorConvertFloat4ToU32(new(accentColor, 0.38f)), 96, 1.5f);
        drawList.AddCircle(center, dialRadius * 0.88f, ImGui.ColorConvertFloat4ToU32(new(accentColor, 0.14f)), 96);

        uint tickColor = ImGui.ColorConvertFloat4ToU32(new(accentColor, 0.28f));
        for (int i = 0; i < 36; i++)
        {
            float angle = i * (MathF.Tau / 36.0f);
            float inner = i % 3 is 0 ? dialRadius * 0.90f : dialRadius * 0.94f;
            Vector2 dir = new(MathF.Cos(angle), MathF.Sin(angle));
            drawList.AddLine(center + (dir * inner), center + (dir * (dialRadius - 2.0f)), tickColor, i % 3 is 0 ? 1.5f : 1.0f);
        }

        float phase = elapsedSeconds * 0.75f;
        for (int i = 0; i < CurveSampleCount; i++)
        {
            float t = (float)i / CurveSampleCount * MathF.Tau;
            float x = MathF.Sin((frequencyX * t) + phase) * curveScale;
            float y = MathF.Sin(frequencyY * t) * curveScale;
            curvePoints[i] = center + new Vector2(x, y);
        }

        fixed (Vector2* pointer = curvePoints)
        {
            drawList.AddPolyline(pointer, curvePoints.Length, ImGui.ColorConvertFloat4ToU32(new(accentColor, 0.16f)), ImDrawFlags.Closed, 6.5f);
            drawList.AddPolyline(pointer, curvePoints.Length, ImGui.ColorConvertFloat4ToU32(new(accentColor, 0.95f)), ImDrawFlags.Closed, 2.0f);
        }

        float headT = elapsedSeconds * 1.2f % MathF.Tau;
        Vector2 headPos = center + new Vector2(MathF.Sin((frequencyX * headT) + phase) * curveScale, MathF.Sin(frequencyY * headT) * curveScale);
        drawList.AddCircleFilled(headPos, 9.0f, ImGui.ColorConvertFloat4ToU32(new(accentColor, 0.28f)));
        drawList.AddCircleFilled(headPos, 4.5f, ImGui.ColorConvertFloat4ToU32(new(1.0f, 1.0f, 1.0f, 0.98f)));
    }
}

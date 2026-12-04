using SkiaSharp;
using Zenith.NET.Extensions.Skia;

namespace ZenithTutorials.Renderers;

internal class SkiaRenderer : Renderer
{
    private static readonly (float Scale, float Speed, float Sweep, SKColor Color)[] OrbitalArcs =
    [
        (0.74f, 42.0f, 128.0f, new SKColor(56, 189, 248)),
        (0.56f, -64.0f, 108.0f, new SKColor(129, 140, 248)),
        (0.38f, 92.0f, 90.0f, new SKColor(251, 191, 36))
    ];

    private readonly SKMaskFilter blurFilter = SKMaskFilter.CreateBlur(SKBlurStyle.Normal, 6.0f);
    private readonly SKFont titleFont = new() { Size = 22.0f };
    private readonly SKFont captionFont = new() { Size = 13.0f };
    private readonly SKPaint skyPaint = new();
    private readonly SKPaint glowPaint = new();
    private readonly SKPaint ribbonFillPaint = new() { IsAntialias = true };
    private readonly SKPaint ribbonLinePaint = new() { IsAntialias = true, IsStroke = true, StrokeWidth = 2.0f };
    private readonly SKPaint titlePaint = new() { Color = new SKColor(238, 244, 252), IsAntialias = true };
    private readonly SKPaint captionPaint = new() { Color = new SKColor(148, 168, 198), IsAntialias = true };
    private readonly SKPaint glassFillPaint = new() { Color = new SKColor(15, 23, 38, 175), IsAntialias = true };
    private readonly SKPaint glassBorderPaint = new() { Color = new SKColor(110, 165, 240, 95), IsAntialias = true, IsStroke = true, StrokeWidth = 1.5f };
    private readonly SKPaint majorTickPaint = new() { Color = new SKColor(186, 214, 248, 170), IsAntialias = true, IsStroke = true, StrokeWidth = 1.6f };
    private readonly SKPaint minorTickPaint = new() { Color = new SKColor(120, 152, 196, 85), IsAntialias = true, IsStroke = true, StrokeWidth = 1.0f };
    private readonly SKPaint trackPaint = new() { Color = new SKColor(58, 76, 106, 90), IsAntialias = true, IsStroke = true, StrokeWidth = 4.0f };
    private readonly SKPaint corePaint = new() { IsAntialias = true, IsStroke = true, StrokeWidth = 4.5f, StrokeCap = SKStrokeCap.Round };
    private readonly SKPaint dotPaint = new() { Color = SKColors.White, IsAntialias = true };
    private readonly SKPaint diamondPaint = new() { Color = new SKColor(226, 238, 255), IsAntialias = true };
    private readonly SKPaint bloomPaint;

    private SkiaTexture? skiaTexture;
    private float elapsedSeconds;

    public SkiaRenderer()
    {
        bloomPaint = new() { IsAntialias = true, IsStroke = true, StrokeWidth = 9.0f, StrokeCap = SKStrokeCap.Round, MaskFilter = blurFilter };

        App.Context.InitializeSkia();
    }

    public override void Update(double deltaSeconds)
    {
        elapsedSeconds += (float)deltaSeconds;
    }

    public override void Render(CommandBuffer commandBuffer, Texture drawable)
    {
        skiaTexture ??= App.Context.CreateSkiaTexture(new()
        {
            Format = App.ColorFormat,
            Width = App.Width,
            Height = App.Height,
            IsMultisamplingEnabled = true
        });

        skiaTexture.Render(DrawCanvas);

        commandBuffer.Transition(skiaTexture, default, skiaTexture.RequiredLayout, TextureLayout.Sampled);

        App.PresentTexture(commandBuffer, drawable, skiaTexture, true);

        commandBuffer.Transition(skiaTexture, default, TextureLayout.Sampled, skiaTexture.RequiredLayout);
    }

    public override void Resize(uint width, uint height)
    {
        DestroySkiaTexture();
    }

    protected override void Destroy()
    {
        DestroySkiaTexture();

        bloomPaint?.Dispose();
        diamondPaint?.Dispose();
        dotPaint?.Dispose();
        corePaint?.Dispose();
        trackPaint?.Dispose();
        minorTickPaint?.Dispose();
        majorTickPaint?.Dispose();
        glassBorderPaint?.Dispose();
        glassFillPaint?.Dispose();
        captionPaint?.Dispose();
        titlePaint?.Dispose();
        ribbonLinePaint?.Dispose();
        ribbonFillPaint?.Dispose();
        glowPaint?.Dispose();
        skyPaint?.Dispose();
        captionFont?.Dispose();
        titleFont?.Dispose();
        blurFilter?.Dispose();
    }

    private void DestroySkiaTexture()
    {
        skiaTexture?.Dispose();
        skiaTexture = null;
    }

    private void DrawCanvas(SKCanvas canvas)
    {
        float width = App.LogicalWidth;
        float height = App.LogicalHeight;
        float centerX = width * 0.5f;
        float centerY = height * 0.48f;

        canvas.Save();
        canvas.Scale(App.DpiScale.X, App.DpiScale.Y);

        using SKShader skyShader = SKShader.CreateLinearGradient(new(0.0f, 0.0f), new(width, height), [new SKColor(10, 14, 24), new SKColor(18, 28, 48), new SKColor(12, 18, 32)], SKShaderTileMode.Clamp);
        skyPaint.Shader = skyShader;
        canvas.DrawRect(0.0f, 0.0f, width, height, skyPaint);
        skyPaint.Shader = null;

        using SKShader glowShader = SKShader.CreateRadialGradient(new(centerX, centerY), MathF.Max(width, height) * 0.45f, [new SKColor(56, 139, 253, 52), new SKColor(139, 92, 246, 18), new SKColor(10, 14, 24, 0)], SKShaderTileMode.Clamp);
        glowPaint.Shader = glowShader;
        canvas.DrawRect(0.0f, 0.0f, width, height, glowPaint);
        glowPaint.Shader = null;

        DrawAuroraRibbon(canvas, width, height, height * 0.56f, 52.0f, 0.8f, new SKColor(56, 189, 248, 72), new SKColor(56, 189, 248, 0));
        DrawAuroraRibbon(canvas, width, height, height * 0.62f, 44.0f, -1.1f, new SKColor(129, 140, 248, 68), new SKColor(129, 140, 248, 0));
        DrawAuroraRibbon(canvas, width, height, height * 0.68f, 36.0f, 1.4f, new SKColor(52, 211, 153, 58), new SKColor(52, 211, 153, 0));

        DrawAstrolabe(canvas, centerX, centerY, MathF.Min(width, height) * 0.30f);

        canvas.DrawText("Zenith.NET + Skia", centerX, height - 56.0f, SKTextAlign.Center, titleFont, titlePaint);
        canvas.DrawText($"{App.Context.GraphicsApi}  |  {App.Width}x{App.Height}  |  4x MSAA Vector Graphics", centerX, height - 32.0f, SKTextAlign.Center, captionFont, captionPaint);

        canvas.Restore();
    }

    private void DrawAuroraRibbon(SKCanvas canvas, float width, float height, float baseY, float waveAmp, float speed, SKColor topColor, SKColor bottomColor)
    {
        float p1Y = baseY + (MathF.Sin((elapsedSeconds * speed) + 0.4f) * waveAmp);
        float p2Y = baseY + (MathF.Cos((elapsedSeconds * speed * 0.85f) + 1.8f) * waveAmp);
        float endY = baseY + (MathF.Sin((elapsedSeconds * speed * 0.7f) + 3.1f) * waveAmp * 0.6f);

        using SKPathBuilder strokeBuilder = new();
        strokeBuilder.MoveTo(-20.0f, baseY);
        strokeBuilder.CubicTo(width * 0.32f, p1Y, width * 0.68f, p2Y, width + 20.0f, endY);
        using SKPath strokePath = strokeBuilder.Detach();

        using SKPathBuilder fillBuilder = new();
        fillBuilder.MoveTo(-20.0f, height + 20.0f);
        fillBuilder.LineTo(-20.0f, baseY);
        fillBuilder.CubicTo(width * 0.32f, p1Y, width * 0.68f, p2Y, width + 20.0f, endY);
        fillBuilder.LineTo(width + 20.0f, height + 20.0f);
        fillBuilder.Close();
        using SKPath fillPath = fillBuilder.Detach();

        using SKShader fillShader = SKShader.CreateLinearGradient(new(0.0f, baseY - waveAmp), new(0.0f, height), [topColor, bottomColor], SKShaderTileMode.Clamp);
        ribbonFillPaint.Shader = fillShader;
        canvas.DrawPath(fillPath, ribbonFillPaint);
        ribbonFillPaint.Shader = null;

        ribbonLinePaint.Color = topColor.WithAlpha(165);
        canvas.DrawPath(strokePath, ribbonLinePaint);
    }

    private void DrawAstrolabe(SKCanvas canvas, float centerX, float centerY, float outerRadius)
    {
        canvas.DrawCircle(centerX, centerY, outerRadius, glassFillPaint);
        canvas.DrawCircle(centerX, centerY, outerRadius, glassBorderPaint);

        for (int i = 0; i < 60; i++)
        {
            float angle = float.DegreesToRadians(i * 6.0f);
            bool isMajor = i % 5 is 0;
            float inner = outerRadius * (isMajor ? 0.87f : 0.92f);
            float outer = outerRadius * 0.97f;
            float cos = MathF.Cos(angle);
            float sin = MathF.Sin(angle);

            canvas.DrawLine(centerX + (cos * inner), centerY + (sin * inner), centerX + (cos * outer), centerY + (sin * outer), isMajor ? majorTickPaint : minorTickPaint);
        }

        for (int i = 0; i < OrbitalArcs.Length; i++)
        {
            (float scale, float speed, float sweep, SKColor color) = OrbitalArcs[i];
            float radius = outerRadius * scale;
            SKRect bounds = new(centerX - radius, centerY - radius, centerX + radius, centerY + radius);
            canvas.DrawOval(bounds, trackPaint);

            float startAngle = (elapsedSeconds * speed % 360.0f) + (i * 55.0f);

            using SKPathBuilder arcBuilder = new();
            arcBuilder.AddArc(bounds, startAngle, sweep);
            using SKPath arcPath = arcBuilder.Detach();

            bloomPaint.Color = color.WithAlpha(135);
            corePaint.Color = color;
            canvas.DrawPath(arcPath, bloomPaint);
            canvas.DrawPath(arcPath, corePaint);

            float endAngle = float.DegreesToRadians(startAngle + sweep);
            canvas.DrawCircle(centerX + (MathF.Cos(endAngle) * radius), centerY + (MathF.Sin(endAngle) * radius), 3.8f, dotPaint);
        }

        float diamondSize = outerRadius * 0.12f;
        using SKPathBuilder diamondBuilder = new();
        diamondBuilder.MoveTo(centerX, centerY - diamondSize);
        diamondBuilder.LineTo(centerX + diamondSize, centerY);
        diamondBuilder.LineTo(centerX, centerY + diamondSize);
        diamondBuilder.LineTo(centerX - diamondSize, centerY);
        diamondBuilder.Close();
        using SKPath diamondPath = diamondBuilder.Detach();
        canvas.DrawPath(diamondPath, diamondPaint);
    }
}

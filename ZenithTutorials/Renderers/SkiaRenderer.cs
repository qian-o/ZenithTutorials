using SkiaSharp;
using Zenith.NET;
using Zenith.NET.Extensions.Skia;
using Zenith.NET.Extensions.Upscaling;

namespace ZenithTutorials.Renderers;

internal class SkiaRenderer : Renderer
{
    private static readonly (float YRatio, float Amplitude, float Speed, SKColor TopColor, SKColor BottomColor)[] AuroraRibbons =
    [
        (0.56f, 52.0f, 0.8f, new SKColor(56, 189, 248, 72), new SKColor(56, 189, 248, 0)),
        (0.62f, 44.0f, -1.1f, new SKColor(129, 140, 248, 68), new SKColor(129, 140, 248, 0)),
        (0.68f, 36.0f, 1.4f, new SKColor(52, 211, 153, 58), new SKColor(52, 211, 153, 0))
    ];

    private static readonly (float Scale, float Speed, float Sweep, SKColor Color)[] OrbitalArcs =
    [
        (0.74f, 42.0f, 128.0f, new SKColor(56, 189, 248)),
        (0.56f, -64.0f, 108.0f, new SKColor(129, 140, 248)),
        (0.38f, 92.0f, 90.0f, new SKColor(251, 191, 36))
    ];

    private readonly SKPaint skyPaint = new();
    private readonly SKPaint glowPaint = new();
    private readonly SKPaint ribbonFillPaint = new() { IsAntialias = true };
    private readonly SKPaint ribbonLinePaint = new() { IsAntialias = true, Style = SKPaintStyle.Stroke, StrokeWidth = 2.0f };
    private readonly SKPaint titlePaint = new() { Color = new SKColor(238, 244, 252), IsAntialias = true };
    private readonly SKPaint captionPaint = new() { Color = new SKColor(148, 168, 198), IsAntialias = true };
    private readonly SKPaint glassFillPaint = new() { Color = new SKColor(15, 23, 38, 175), IsAntialias = true };
    private readonly SKPaint glassBorderPaint = new() { Color = new SKColor(110, 165, 240, 95), IsAntialias = true, Style = SKPaintStyle.Stroke, StrokeWidth = 1.5f };
    private readonly SKPaint majorTickPaint = new() { Color = new SKColor(186, 214, 248, 170), IsAntialias = true, Style = SKPaintStyle.Stroke, StrokeWidth = 1.6f };
    private readonly SKPaint minorTickPaint = new() { Color = new SKColor(120, 152, 196, 85), IsAntialias = true, Style = SKPaintStyle.Stroke, StrokeWidth = 1.0f };
    private readonly SKPaint trackPaint = new() { Color = new SKColor(58, 76, 106, 90), IsAntialias = true, Style = SKPaintStyle.Stroke, StrokeWidth = 4.0f };
    private readonly SKPaint outerGlowPaint = new() { IsAntialias = true, Style = SKPaintStyle.Stroke, StrokeWidth = 14.0f, StrokeCap = SKStrokeCap.Round };
    private readonly SKPaint innerGlowPaint = new() { IsAntialias = true, Style = SKPaintStyle.Stroke, StrokeWidth = 8.5f, StrokeCap = SKStrokeCap.Round };
    private readonly SKPaint corePaint = new() { IsAntialias = true, Style = SKPaintStyle.Stroke, StrokeWidth = 4.2f, StrokeCap = SKStrokeCap.Round };
    private readonly SKPaint dotPaint = new() { Color = SKColors.White, IsAntialias = true };
    private readonly SKPaint diamondPaint = new() { Color = new SKColor(226, 238, 255), IsAntialias = true };
    private readonly SKPathBuilder pathBuilder = new();
    private readonly SKShader?[] ribbonShaders = new SKShader?[AuroraRibbons.Length];
    private readonly SKFont titleFont;
    private readonly SKFont captionFont;
    private readonly Action<SKCanvas> drawCanvas;

    private SkiaTexture? texture;
    private SKShader? skyShader;
    private SKShader? glowShader;
    private SKPath? diamondPath;
    private string captionText = string.Empty;
    private float cachedWidth;
    private float cachedHeight;
    private float elapsedSeconds;

    public SkiaRenderer()
    {
        string family;
        if (OperatingSystem.IsWindows())
        {
            family = "Segoe UI";
        }
        else if (OperatingSystem.IsMacOS())
        {
            family = "SF Pro Text";
        }
        else
        {
            family = "Noto Sans";
        }

        using SKTypeface regular = SKTypeface.FromFamilyName(family, SKFontStyleWeight.Normal, SKFontStyleWidth.Normal, SKFontStyleSlant.Upright);

        titleFont = new(regular, 22.0f)
        {
            Subpixel = true,
            Edging = SKFontEdging.SubpixelAntialias,
            Hinting = SKFontHinting.Slight
        };

        captionFont = new(regular, 13.0f)
        {
            Subpixel = true,
            Edging = SKFontEdging.SubpixelAntialias,
            Hinting = SKFontHinting.Slight
        };

        drawCanvas = DrawCanvas;

        Resize(App.PhysicalWidth, App.PhysicalHeight);
    }

    public override void Update(double deltaSeconds)
    {
        elapsedSeconds += (float)deltaSeconds;
    }

    public override FrameGenerationSwapChainArgs? Render(CommandBuffer commandBuffer, Texture drawable, double deltaSeconds)
    {
        texture!.Render(drawCanvas);

        commandBuffer.BeginDebugEvent("Skia");

        commandBuffer.Transition(texture, default, texture.RequiredLayout, TextureLayout.CopySrc);
        commandBuffer.Transition(drawable, default, TextureLayout.ColorAttachment, TextureLayout.CopyDst);

        commandBuffer.CopyTexture(texture, default, default, drawable, default, default, new()
        {
            Width = texture.Desc.Width,
            Height = texture.Desc.Height,
            Depth = 1
        });

        commandBuffer.Transition(drawable, default, TextureLayout.CopyDst, TextureLayout.ColorAttachment);
        commandBuffer.Transition(texture, default, TextureLayout.CopySrc, texture.RequiredLayout);

        commandBuffer.EndDebugEvent();

        return null;
    }

    public override void Resize(uint width, uint height)
    {
        if (texture?.Desc.Format is App.ColorFormat && texture.Desc.Width == width && texture.Desc.Height == height)
        {
            return;
        }

        DestroyResources();
        CreateResources(width, height);
    }

    protected override void Destroy()
    {
        DestroyResources();

        captionFont?.Dispose();
        titleFont?.Dispose();
        pathBuilder?.Dispose();
        diamondPaint?.Dispose();
        dotPaint?.Dispose();
        corePaint?.Dispose();
        innerGlowPaint?.Dispose();
        outerGlowPaint?.Dispose();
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
    }

    private void CreateResources(uint width, uint height)
    {
        texture = App.Context.CreateSkiaTexture(new()
        {
            Format = App.ColorFormat,
            Width = width,
            Height = height,
            IsMultisamplingEnabled = true
        });

        captionText = $"{App.Context.GraphicsApi}  |  {width}x{height}  |  4x MSAA Vector Graphics";
    }

    private void DestroyResources()
    {
        DestroyCachedGeometry();

        texture?.Dispose();
        texture = null;
    }

    private void EnsureCachedGeometry(float width, float height)
    {
        if (cachedWidth == width && cachedHeight == height && skyShader is not null)
        {
            return;
        }

        DestroyCachedGeometry();

        cachedWidth = width;
        cachedHeight = height;

        float centerX = width * 0.5f;
        float centerY = height * 0.48f;

        skyShader = SKShader.CreateLinearGradient(new(0.0f, 0.0f), new(width, height), [new SKColor(10, 14, 24), new SKColor(18, 28, 48), new SKColor(12, 18, 32)], SKShaderTileMode.Clamp);
        glowShader = SKShader.CreateRadialGradient(new(centerX, centerY), MathF.Max(width, height) * 0.45f, [new SKColor(56, 139, 253, 52), new SKColor(139, 92, 246, 18), new SKColor(10, 14, 24, 0)], SKShaderTileMode.Clamp);

        for (int i = 0; i < AuroraRibbons.Length; i++)
        {
            (float yRatio, float amplitude, _, SKColor topColor, SKColor bottomColor) = AuroraRibbons[i];
            ribbonShaders[i] = SKShader.CreateLinearGradient(new(0.0f, (height * yRatio) - amplitude), new(0.0f, height), [topColor, bottomColor], SKShaderTileMode.Clamp);
        }

        float diamondSize = MathF.Min(width, height) * 0.30f * 0.12f;
        pathBuilder.MoveTo(centerX, centerY - diamondSize);
        pathBuilder.LineTo(centerX + diamondSize, centerY);
        pathBuilder.LineTo(centerX, centerY + diamondSize);
        pathBuilder.LineTo(centerX - diamondSize, centerY);
        pathBuilder.Close();
        diamondPath = pathBuilder.Detach();

        skyPaint.Shader = skyShader;
        glowPaint.Shader = glowShader;
    }

    private void DestroyCachedGeometry()
    {
        skyPaint.Shader = null;
        glowPaint.Shader = null;
        ribbonFillPaint.Shader = null;

        diamondPath?.Dispose();
        diamondPath = null;

        for (int i = ribbonShaders.Length - 1; i >= 0; i--)
        {
            ribbonShaders[i]?.Dispose();
            ribbonShaders[i] = null;
        }

        glowShader?.Dispose();
        glowShader = null;
        skyShader?.Dispose();
        skyShader = null;

        cachedWidth = 0.0f;
        cachedHeight = 0.0f;
    }

    private void DrawCanvas(SKCanvas canvas)
    {
        float width = App.LogicalWidth;
        float height = App.LogicalHeight;
        float centerX = width * 0.5f;
        float centerY = height * 0.48f;

        EnsureCachedGeometry(width, height);

        canvas.Clear(new(10, 14, 24));

        canvas.Save();
        canvas.Scale(App.DpiScale.X, App.DpiScale.Y);

        canvas.DrawRect(0.0f, 0.0f, width, height, skyPaint);
        canvas.DrawRect(0.0f, 0.0f, width, height, glowPaint);

        for (int i = 0; i < AuroraRibbons.Length; i++)
        {
            (float yRatio, float amplitude, float speed, SKColor topColor, _) = AuroraRibbons[i];
            DrawAuroraRibbon(canvas, width, height, height * yRatio, amplitude, speed, topColor, ribbonShaders[i]!);
        }

        DrawAstrolabe(canvas, centerX, centerY, MathF.Min(width, height) * 0.30f);

        canvas.DrawText("Zenith.NET + Skia", centerX, height - 56.0f, SKTextAlign.Center, titleFont, titlePaint);
        canvas.DrawText(captionText, centerX, height - 32.0f, SKTextAlign.Center, captionFont, captionPaint);

        canvas.Restore();
    }

    private void DrawAuroraRibbon(SKCanvas canvas, float width, float height, float baseY, float waveAmp, float speed, SKColor topColor, SKShader fillShader)
    {
        float p1Y = baseY + (MathF.Sin((elapsedSeconds * speed) + 0.4f) * waveAmp);
        float p2Y = baseY + (MathF.Cos((elapsedSeconds * speed * 0.85f) + 1.8f) * waveAmp);
        float endY = baseY + (MathF.Sin((elapsedSeconds * speed * 0.7f) + 3.1f) * waveAmp * 0.6f);

        pathBuilder.MoveTo(-20.0f, baseY);
        pathBuilder.CubicTo(width * 0.32f, p1Y, width * 0.68f, p2Y, width + 20.0f, endY);
        using SKPath strokePath = pathBuilder.Detach();

        pathBuilder.MoveTo(-20.0f, height + 20.0f);
        pathBuilder.LineTo(-20.0f, baseY);
        pathBuilder.CubicTo(width * 0.32f, p1Y, width * 0.68f, p2Y, width + 20.0f, endY);
        pathBuilder.LineTo(width + 20.0f, height + 20.0f);
        pathBuilder.Close();
        using SKPath fillPath = pathBuilder.Detach();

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

        // Multi-ring translucent strokes replace SKMaskFilter blur to keep rendering single-pass on D3D12.
        for (int i = 0; i < OrbitalArcs.Length; i++)
        {
            (float scale, float speed, float sweep, SKColor color) = OrbitalArcs[i];
            float radius = outerRadius * scale;
            SKRect bounds = new(centerX - radius, centerY - radius, centerX + radius, centerY + radius);
            canvas.DrawOval(bounds, trackPaint);

            float startAngle = ((elapsedSeconds * speed) % 360.0f) + (i * 55.0f);

            pathBuilder.AddArc(bounds, startAngle, sweep);
            using SKPath arcPath = pathBuilder.Detach();

            outerGlowPaint.Color = color.WithAlpha(42);
            innerGlowPaint.Color = color.WithAlpha(105);
            corePaint.Color = color;
            canvas.DrawPath(arcPath, outerGlowPaint);
            canvas.DrawPath(arcPath, innerGlowPaint);
            canvas.DrawPath(arcPath, corePaint);

            float endAngle = float.DegreesToRadians(startAngle + sweep);
            canvas.DrawCircle(centerX + (MathF.Cos(endAngle) * radius), centerY + (MathF.Sin(endAngle) * radius), 3.8f, dotPaint);
        }

        if (diamondPath is not null)
        {
            canvas.DrawPath(diamondPath, diamondPaint);
        }
    }
}

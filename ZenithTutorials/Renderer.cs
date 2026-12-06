using System.Numerics;
using Hexa.NET.ImGui;
using Zenith.NET;
using Zenith.NET.Extensions.ImGui;
using Zenith.NET.Extensions.Upscaling;

namespace ZenithTutorials;

internal abstract class Renderer : DisposableObject
{
    public virtual bool HasSettings => false;

    public virtual bool IsFrameGenerationEnabled => false;

    public virtual Texture? Output => null;

    public virtual void Update(double deltaSeconds)
    {
    }

    public virtual void DrawSettings()
    {
    }

    public virtual void DrawUI()
    {
        if (Output is Texture output)
        {
            ImGui.GetBackgroundDrawList().AddImage(output.ImGuiBinding, Vector2.Zero, new(App.LogicalWidth, App.LogicalHeight));
        }
    }

    public abstract FrameGenerationSwapChainArgs? Render(CommandBuffer commandBuffer, Texture drawable, double deltaSeconds);

    public virtual void Resize(uint width, uint height)
    {
    }
}

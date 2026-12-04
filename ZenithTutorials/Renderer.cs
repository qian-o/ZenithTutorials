namespace ZenithTutorials;

internal abstract class Renderer : DisposableObject
{
    public virtual void Update(double deltaSeconds)
    {
    }

    public virtual void DrawUI()
    {
    }

    public abstract void Render(CommandBuffer commandBuffer, Texture drawable);

    public virtual void Resize(uint width, uint height)
    {
    }
}

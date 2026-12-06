using System.Numerics;
using Hexa.NET.ImGui;
using Zenith.NET;
using Zenith.NET.Extensions.ImGui;

namespace ZenithTutorials.Helpers;

internal static class ImGuiHelper
{
    public static void Overlay(Action action)
    {
        ImGui.SetNextWindowPos(new(10.0f, 10.0f), ImGuiCond.Always, new(0.0f, 0.0f));
        ImGui.SetNextWindowBgAlpha(0.35f);

        if (ImGui.Begin("Overlay", ImGuiWindowFlags.NoMove | ImGuiWindowFlags.AlwaysAutoResize | ImGuiWindowFlags.NoFocusOnAppearing | ImGuiWindowFlags.NoDocking | ImGuiWindowFlags.NoDecoration | ImGuiWindowFlags.NoInputs))
        {
            action();
        }

        ImGui.End();
    }

    public static void Settings(Action action)
    {
        ImGui.SetNextWindowPos(new(ImGui.GetIO().DisplaySize.X - 10.0f, 10.0f), ImGuiCond.Always, new(1.0f, 0.0f));

        if (ImGui.Begin("Settings", ImGuiWindowFlags.NoMove | ImGuiWindowFlags.AlwaysAutoResize))
        {
            action();
        }

        ImGui.End();
    }

    public static void SplitComparison(Texture leftTexture, string leftLabel, Texture rightTexture, string rightLabel, ref float splitRatio, ref bool isDragging)
    {
        float width = App.LogicalWidth;
        float height = App.LogicalHeight;
        if (width <= 0.0f || height <= 0.0f)
        {
            return;
        }

        const float HandleRadius = 16.0f;
        const float GrabHalfWidth = 10.0f;

        splitRatio = Math.Clamp(splitRatio, 0.0f, 1.0f);
        float splitX = splitRatio * width;
        Vector2 handleCenter = new(splitX, height * 0.5f);

        ImGuiIOPtr io = ImGui.GetIO();
        bool isNearDivider = MathF.Abs(io.MousePos.X - splitX) <= GrabHalfWidth || Vector2.DistanceSquared(io.MousePos, handleCenter) <= ((HandleRadius + 4.0f) * (HandleRadius + 4.0f));
        bool isHovered = !io.WantCaptureMouse && isNearDivider;

        if (isHovered && ImGui.IsMouseClicked(ImGuiMouseButton.Left))
        {
            isDragging = true;
        }

        if (isDragging)
        {
            if (ImGui.IsMouseDown(ImGuiMouseButton.Left))
            {
                splitRatio = Math.Clamp(io.MousePos.X / width, 0.0f, 1.0f);
                splitX = splitRatio * width;
                handleCenter = new(splitX, height * 0.5f);
            }
            else
            {
                isDragging = false;
            }
        }

        if (isHovered || isDragging)
        {
            ImGui.SetMouseCursor(ImGuiMouseCursor.ResizeEw);
        }

        ImDrawListPtr drawList = ImGui.GetBackgroundDrawList();

        if (splitX > 0.0f)
        {
            drawList.AddImage(leftTexture.ImGuiBinding, Vector2.Zero, new(splitX, height), Vector2.Zero, new Vector2(splitRatio, 1.0f));
        }

        if (splitX < width)
        {
            drawList.AddImage(rightTexture.ImGuiBinding, new(splitX, 0.0f), new(width, height), new Vector2(splitRatio, 0.0f), Vector2.One);
        }

        bool isActive = isHovered || isDragging;
        uint shadowColor = ImGui.ColorConvertFloat4ToU32(new(0.0f, 0.0f, 0.0f, 0.45f));
        uint lineColor = ImGui.ColorConvertFloat4ToU32(new(1.0f, 1.0f, 1.0f, isActive ? 1.0f : 0.90f));
        uint handleBgColor = ImGui.ColorConvertFloat4ToU32(isActive ? new(0.16f, 0.23f, 0.34f, 0.95f) : new(0.08f, 0.11f, 0.16f, 0.88f));

        drawList.AddLine(new(splitX, 0.0f), new(splitX, height), shadowColor, 3.5f);
        drawList.AddLine(new(splitX, 0.0f), new(splitX, height), lineColor, 1.5f);

        drawList.AddCircleFilled(handleCenter, HandleRadius + 1.5f, shadowColor, 32);
        drawList.AddCircleFilled(handleCenter, HandleRadius, handleBgColor, 32);
        drawList.AddCircle(handleCenter, HandleRadius, lineColor, 32, 1.5f);

        drawList.AddTriangleFilled(new(handleCenter.X - 9.0f, handleCenter.Y), new(handleCenter.X - 3.5f, handleCenter.Y - 4.5f), new(handleCenter.X - 3.5f, handleCenter.Y + 4.5f), lineColor);
        drawList.AddTriangleFilled(new(handleCenter.X + 9.0f, handleCenter.Y), new(handleCenter.X + 3.5f, handleCenter.Y + 4.5f), new(handleCenter.X + 3.5f, handleCenter.Y - 4.5f), lineColor);

        const float BadgePaddingX = 8.0f;
        const float BadgePaddingY = 4.0f;
        const float BadgeGap = 12.0f;

        Vector2 leftTextSize = ImGui.CalcTextSize(leftLabel);
        Vector2 rightTextSize = ImGui.CalcTextSize(rightLabel);
        float badgeY = height - leftTextSize.Y - (BadgePaddingY * 2.0f) - 14.0f;

        float leftBadgeWidth = leftTextSize.X + (BadgePaddingX * 2.0f);
        float leftBadgeX = splitX - BadgeGap - leftBadgeWidth;
        if (leftBadgeX >= 10.0f)
        {
            DrawBadge(drawList, new(leftBadgeX, badgeY), leftTextSize, leftLabel, BadgePaddingX, BadgePaddingY);
        }

        float rightBadgeWidth = rightTextSize.X + (BadgePaddingX * 2.0f);
        float rightBadgeX = splitX + BadgeGap;
        if (rightBadgeX + rightBadgeWidth <= width - 10.0f)
        {
            DrawBadge(drawList, new(rightBadgeX, badgeY), rightTextSize, rightLabel, BadgePaddingX, BadgePaddingY);
        }
    }

    private static void DrawBadge(ImDrawListPtr drawList, Vector2 position, Vector2 textSize, string label, float paddingX, float paddingY)
    {
        Vector2 max = new(position.X + textSize.X + (paddingX * 2.0f), position.Y + textSize.Y + (paddingY * 2.0f));
        uint bgColor = ImGui.ColorConvertFloat4ToU32(new(0.06f, 0.08f, 0.12f, 0.72f));
        uint borderColor = ImGui.ColorConvertFloat4ToU32(new(1.0f, 1.0f, 1.0f, 0.22f));
        uint textColor = ImGui.ColorConvertFloat4ToU32(new(1.0f, 1.0f, 1.0f, 0.95f));

        drawList.AddRectFilled(position, max, bgColor, 4.0f);
        drawList.AddRect(position, max, borderColor, 4.0f);
        drawList.AddText(new(position.X + paddingX, position.Y + paddingY), textColor, label);
    }
}

using Hexa.NET.ImGui;
using Silk.NET.Input;
using Zenith.NET.Extensions.ImGui;

namespace ZenithTutorials;

internal unsafe class ImGuiController : DisposableObject, IImGuiPlatform
{
    private readonly IMouse? mouse;
    private readonly IKeyboard? keyboard;

    public ImGuiController(IInputContext input)
    {
        mouse = input.Mice.Count > 0 ? input.Mice[0] : null;
        keyboard = input.Keyboards.Count > 0 ? input.Keyboards[0] : null;

        mouse?.MouseDown += OnMouseDown;
        mouse?.MouseUp += OnMouseUp;
        mouse?.MouseMove += OnMouseMove;
        mouse?.Scroll += OnMouseScroll;

        keyboard?.KeyDown += OnKeyDown;
        keyboard?.KeyUp += OnKeyUp;
        keyboard?.KeyChar += OnKeyChar;
    }

    public string ClipboardText
    {
        get => keyboard?.ClipboardText ?? string.Empty;
        set => keyboard?.ClipboardText = value;
    }

    public event EventHandler<ImGuiInputArgs>? Input;

    public void Initialize(ImGuiIOPtr io)
    {
        io.IniFilename = null;
        io.LogFilename = null;

        ApplyStyle();
    }

    public void SetCursor(ImGuiMouseCursor cursor)
    {
        mouse?.Cursor.StandardCursor = cursor switch
        {
            ImGuiMouseCursor.Arrow => StandardCursor.Arrow,
            ImGuiMouseCursor.TextInput => StandardCursor.IBeam,
            ImGuiMouseCursor.ResizeAll => StandardCursor.ResizeAll,
            ImGuiMouseCursor.ResizeNs => StandardCursor.VResize,
            ImGuiMouseCursor.ResizeEw => StandardCursor.HResize,
            ImGuiMouseCursor.ResizeNesw => StandardCursor.NeswResize,
            ImGuiMouseCursor.ResizeNwse => StandardCursor.NwseResize,
            ImGuiMouseCursor.Hand => StandardCursor.Hand,
            ImGuiMouseCursor.NotAllowed => StandardCursor.NotAllowed,
            _ => StandardCursor.Default
        };
    }

    public void SetImeData(ImGuiViewportPtr viewport, ImGuiPlatformImeDataPtr data)
    {
    }

    protected override void Destroy()
    {
        keyboard?.KeyChar -= OnKeyChar;
        keyboard?.KeyUp -= OnKeyUp;
        keyboard?.KeyDown -= OnKeyDown;

        mouse?.Scroll -= OnMouseScroll;
        mouse?.MouseMove -= OnMouseMove;
        mouse?.MouseUp -= OnMouseUp;
        mouse?.MouseDown -= OnMouseDown;
    }

    private void OnMouseDown(IMouse mouse, MouseButton button)
    {
        if (button >= MouseButton.Left && button <= MouseButton.Button5)
        {
            Input?.Invoke(this, new(ImGuiInput.MouseDown) { MouseButton = (ImGuiMouseButton)button });
        }
    }

    private void OnMouseUp(IMouse mouse, MouseButton button)
    {
        if (button >= MouseButton.Left && button <= MouseButton.Button5)
        {
            Input?.Invoke(this, new(ImGuiInput.MouseUp) { MouseButton = (ImGuiMouseButton)button });
        }
    }

    private void OnMouseMove(IMouse mouse, Vector2 position)
    {
        Input?.Invoke(this, new(ImGuiInput.MouseMove) { Position = position });
    }

    private void OnMouseScroll(IMouse mouse, ScrollWheel offset)
    {
        Input?.Invoke(this, new(ImGuiInput.MouseWheel) { Offset = new(offset.X, offset.Y) });
    }

    private void OnKeyDown(IKeyboard keyboard, Key key, int scanCode)
    {
        Input?.Invoke(this, new(ImGuiInput.KeyDown) { Key = TranslateKey(key) });
        Input?.Invoke(this, new(ImGuiInput.KeyDown) { Key = TranslateModifier(key) });
    }

    private void OnKeyUp(IKeyboard keyboard, Key key, int scanCode)
    {
        Input?.Invoke(this, new(ImGuiInput.KeyUp) { Key = TranslateKey(key) });
        Input?.Invoke(this, new(ImGuiInput.KeyUp) { Key = TranslateModifier(key) });
    }

    private void OnKeyChar(IKeyboard keyboard, char c)
    {
        Input?.Invoke(this, new(ImGuiInput.TextInput) { Character = c });
    }

    private static void ApplyStyle()
    {
        ImGuiStylePtr style = ImGui.GetStyle();
        style.WindowRounding = 7.0f;
        style.ChildRounding = 5.0f;
        style.FrameRounding = 4.0f;
        style.PopupRounding = 5.0f;
        style.ScrollbarRounding = 4.0f;
        style.GrabRounding = 3.0f;
        style.WindowBorderSize = 1.0f;
        style.FramePadding = new(8.0f, 4.0f);
        style.ItemSpacing = new(8.0f, 6.0f);

        style.Colors[(int)ImGuiCol.WindowBg] = new(0.07f, 0.09f, 0.13f, 0.94f);
        style.Colors[(int)ImGuiCol.PopupBg] = new(0.08f, 0.105f, 0.15f, 0.96f);
        style.Colors[(int)ImGuiCol.Border] = new(0.24f, 0.32f, 0.45f, 0.48f);
        style.Colors[(int)ImGuiCol.TitleBg] = new(0.09f, 0.12f, 0.18f, 1.0f);
        style.Colors[(int)ImGuiCol.TitleBgActive] = new(0.13f, 0.19f, 0.29f, 1.0f);
        style.Colors[(int)ImGuiCol.FrameBg] = new(0.11f, 0.15f, 0.22f, 0.90f);
        style.Colors[(int)ImGuiCol.FrameBgHovered] = new(0.16f, 0.23f, 0.34f, 0.95f);
        style.Colors[(int)ImGuiCol.FrameBgActive] = new(0.20f, 0.30f, 0.44f, 1.0f);
        style.Colors[(int)ImGuiCol.Button] = new(0.15f, 0.24f, 0.38f, 0.90f);
        style.Colors[(int)ImGuiCol.ButtonHovered] = new(0.21f, 0.34f, 0.54f, 1.0f);
        style.Colors[(int)ImGuiCol.ButtonActive] = new(0.25f, 0.42f, 0.66f, 1.0f);
        style.Colors[(int)ImGuiCol.Header] = new(0.16f, 0.26f, 0.42f, 0.78f);
        style.Colors[(int)ImGuiCol.HeaderHovered] = new(0.22f, 0.36f, 0.58f, 0.92f);
        style.Colors[(int)ImGuiCol.HeaderActive] = new(0.26f, 0.44f, 0.70f, 1.0f);
        style.Colors[(int)ImGuiCol.SliderGrab] = new(0.32f, 0.68f, 0.94f, 0.95f);
        style.Colors[(int)ImGuiCol.SliderGrabActive] = new(0.46f, 0.78f, 0.98f, 1.0f);
        style.Colors[(int)ImGuiCol.CheckMark] = new(0.38f, 0.76f, 0.98f, 1.0f);
        style.Colors[(int)ImGuiCol.Separator] = new(0.24f, 0.32f, 0.45f, 0.45f);
    }

    private static ImGuiKey TranslateKey(Key key)
    {
        if (key >= Key.Number0 && key <= Key.Number9)
        {
            return ImGuiKey.Key0 + (key - Key.Number0);
        }

        if (key >= Key.A && key <= Key.Z)
        {
            return ImGuiKey.A + (key - Key.A);
        }

        if (key >= Key.F1 && key <= Key.F24)
        {
            return ImGuiKey.F1 + (key - Key.F1);
        }

        return key switch
        {
            Key.Tab => ImGuiKey.Tab,
            Key.Left => ImGuiKey.LeftArrow,
            Key.Right => ImGuiKey.RightArrow,
            Key.Up => ImGuiKey.UpArrow,
            Key.Down => ImGuiKey.DownArrow,
            Key.PageUp => ImGuiKey.PageUp,
            Key.PageDown => ImGuiKey.PageDown,
            Key.Home => ImGuiKey.Home,
            Key.End => ImGuiKey.End,
            Key.Insert => ImGuiKey.Insert,
            Key.Delete => ImGuiKey.Delete,
            Key.Backspace => ImGuiKey.Backspace,
            Key.Space => ImGuiKey.Space,
            Key.Enter => ImGuiKey.Enter,
            Key.Escape => ImGuiKey.Escape,
            Key.Apostrophe => ImGuiKey.Apostrophe,
            Key.Comma => ImGuiKey.Comma,
            Key.Minus => ImGuiKey.Minus,
            Key.Period => ImGuiKey.Period,
            Key.Slash => ImGuiKey.Slash,
            Key.Semicolon => ImGuiKey.Semicolon,
            Key.Equal => ImGuiKey.Equal,
            Key.LeftBracket => ImGuiKey.LeftBracket,
            Key.BackSlash => ImGuiKey.Backslash,
            Key.RightBracket => ImGuiKey.RightBracket,
            Key.GraveAccent => ImGuiKey.GraveAccent,
            Key.CapsLock => ImGuiKey.CapsLock,
            Key.ScrollLock => ImGuiKey.ScrollLock,
            Key.NumLock => ImGuiKey.NumLock,
            Key.PrintScreen => ImGuiKey.PrintScreen,
            Key.Pause => ImGuiKey.Pause,
            Key.Keypad0 => ImGuiKey.Keypad0,
            Key.Keypad1 => ImGuiKey.Keypad1,
            Key.Keypad2 => ImGuiKey.Keypad2,
            Key.Keypad3 => ImGuiKey.Keypad3,
            Key.Keypad4 => ImGuiKey.Keypad4,
            Key.Keypad5 => ImGuiKey.Keypad5,
            Key.Keypad6 => ImGuiKey.Keypad6,
            Key.Keypad7 => ImGuiKey.Keypad7,
            Key.Keypad8 => ImGuiKey.Keypad8,
            Key.Keypad9 => ImGuiKey.Keypad9,
            Key.KeypadDecimal => ImGuiKey.KeypadDecimal,
            Key.KeypadDivide => ImGuiKey.KeypadDivide,
            Key.KeypadMultiply => ImGuiKey.KeypadMultiply,
            Key.KeypadSubtract => ImGuiKey.KeypadSubtract,
            Key.KeypadAdd => ImGuiKey.KeypadAdd,
            Key.KeypadEnter => ImGuiKey.KeypadEnter,
            Key.KeypadEqual => ImGuiKey.KeypadEqual,
            Key.ShiftLeft => ImGuiKey.LeftShift,
            Key.ControlLeft => ImGuiKey.LeftCtrl,
            Key.AltLeft => ImGuiKey.LeftAlt,
            Key.SuperLeft => ImGuiKey.LeftSuper,
            Key.ShiftRight => ImGuiKey.RightShift,
            Key.ControlRight => ImGuiKey.RightCtrl,
            Key.AltRight => ImGuiKey.RightAlt,
            Key.SuperRight => ImGuiKey.RightSuper,
            Key.Menu => ImGuiKey.Menu,
            _ => ImGuiKey.None
        };
    }

    private static ImGuiKey TranslateModifier(Key key)
    {
        return key switch
        {
            Key.ShiftLeft or
            Key.ShiftRight => ImGuiKey.ModShift,

            Key.ControlLeft or
            Key.ControlRight => ImGuiKey.ModCtrl,

            Key.AltLeft or
            Key.AltRight => ImGuiKey.ModAlt,

            Key.SuperLeft or
            Key.SuperRight => ImGuiKey.ModSuper,

            _ => ImGuiKey.None
        };
    }
}

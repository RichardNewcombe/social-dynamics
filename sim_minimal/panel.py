"""
A small clickable panel (Dear ImGui) for the glfw + moderngl viewers.

Create the Panel AFTER the window's own glfw callbacks are set: ImGui then
passes every event on to them. Those callbacks should ignore the mouse while
panel.wants_mouse() and the keyboard while panel.wants_keyboard().

    panel = Panel(window)
    ...each frame, after drawing the scene:
    if panel.begin('Options'):
        state['x'] = panel.checkbox('Label  [X]', state['x'], 'what it does')
    panel.end()
"""

import ctypes

from .window import glfw  # noqa: F401  (must load before imgui_bundle)
from imgui_bundle import imgui


COLUMN = 350       # window width the viewers set aside for the panel


class Panel:
    def __init__(self, window, width=330):
        self.width = width
        imgui.create_context()
        imgui.get_io().set_ini_filename('')     # do not write imgui.ini
        # Space, arrows etc. belong to the viewer's shortcuts
        imgui.get_io().config_flags &= ~imgui.ConfigFlags_.nav_enable_keyboard.value
        # Lighter boxes, so unselected options are visible
        imgui.get_style().set_color_(imgui.Col_.frame_bg.value, imgui.ImVec4(0.32, 0.36, 0.44, 1.0))
        address = ctypes.cast(window, ctypes.c_void_p).value
        imgui.backends.glfw_init_for_opengl(address, True)
        imgui.backends.opengl3_init('#version 410')

    def wants_mouse(self):
        return imgui.get_io().want_capture_mouse

    def wants_keyboard(self):
        """True only while typing in a text box."""
        return imgui.get_io().want_text_input

    def begin(self, title):
        """Start the panel; False if the user has collapsed it."""
        imgui.backends.opengl3_new_frame()
        imgui.backends.glfw_new_frame()
        imgui.new_frame()
        imgui.set_next_window_pos(imgui.ImVec2(10, 10), imgui.Cond_.first_use_ever.value)
        # as tall as its contents need, scrolling if that is taller than the window
        tallest = max(100, imgui.get_io().display_size.y - 20)
        imgui.set_next_window_size_constraints(imgui.ImVec2(self.width, 0),
                                               imgui.ImVec2(self.width, tallest))
        imgui.set_next_window_size(imgui.ImVec2(self.width, 0))
        imgui.set_next_window_bg_alpha(0.85)
        return imgui.begin(title)[0]

    def end(self):
        imgui.end()
        imgui.render()
        imgui.backends.opengl3_render_draw_data(imgui.get_draw_data())

    def skip(self):
        """Call instead of begin/end while the panel is hidden: keeps ImGui's
        input up to date, so old clicks are not replayed when it reappears."""
        imgui.backends.opengl3_new_frame()
        imgui.backends.glfw_new_frame()
        imgui.new_frame()
        imgui.end_frame()

    def close(self):
        imgui.backends.opengl3_shutdown()
        imgui.backends.glfw_shutdown()
        imgui.destroy_context()

    # Widgets: each returns the new value and shows `tip` on hover
    @staticmethod
    def _tip(tip):
        if tip and imgui.is_item_hovered():
            imgui.set_tooltip(tip)

    def heading(self, label):
        imgui.separator_text(label)

    def text(self, label):
        imgui.text_wrapped(label)

    def button(self, label, tip='', same_line=False):
        if same_line:
            imgui.same_line()
        hit = imgui.button(label)
        self._tip(tip)
        return hit

    def checkbox(self, label, value, tip=''):
        value = imgui.checkbox(label, value)[1]
        self._tip(tip)
        return value

    def choice(self, options, value, tips=None):
        """One radio button per line. options: {value: label}."""
        for key, label in options.items():
            if imgui.radio_button(label, key == value):
                value = key
            self._tip((tips or {}).get(key, ''))
        return value

    def slider(self, label, value, lo, hi, tip='', log=False):
        """Integer slider; ctrl/cmd-click to type a value."""
        flags = imgui.SliderFlags_.always_clamp.value
        if log:
            flags |= imgui.SliderFlags_.logarithmic.value
        imgui.set_next_item_width(self.width * 0.41)
        value = imgui.slider_int(label, int(value), lo, hi, '%d', flags)[1]
        self._tip(tip)
        return value

    def slider_float(self, label, value, lo, hi, tip='', log=False, show='%.3f'):
        """Decimal slider; ctrl/cmd-click to type a value."""
        flags = imgui.SliderFlags_.always_clamp.value
        if log:
            flags |= imgui.SliderFlags_.logarithmic.value
        imgui.set_next_item_width(self.width * 0.41)
        value = imgui.slider_float(label, float(value), lo, hi, show, flags)[1]
        self._tip(tip)
        return value

    def slider_typed(self, label, value, lo, hi, most, tip='', log=False):
        """Decimal slider from lo to hi with a box to type in beside it; a typed
        value (Enter or click away) may go up to most, beyond the slider."""
        flags = imgui.SliderFlags_.always_clamp.value | imgui.SliderFlags_.no_input.value
        if log:
            flags |= imgui.SliderFlags_.logarithmic.value
        gap = imgui.get_style().item_inner_spacing.x
        box = self.width * 0.17
        imgui.set_next_item_width(self.width * 0.41 - box - gap)
        moved, slid = imgui.slider_float('##slide ' + label, min(float(value), hi), lo, hi, '', flags)
        self._tip(tip)
        imgui.same_line(0, gap)
        imgui.set_next_item_width(box)
        typed = imgui.input_float(label, float(value), 0.0, 0.0, '%.4g')[1]
        done = imgui.is_item_deactivated_after_edit()
        self._tip(tip + '\nType any number up to %g and press Enter' % most)
        if imgui.is_item_active() or done:
            self._typing = label, typed
        if done:
            return min(max(self._typing[1], lo), most)
        return slid if moved else value

    def text_input(self, label, value, tip=''):
        """Returns (text, entered): entered is True when Enter is pressed."""
        imgui.set_next_item_width(self.width * 0.41)
        entered, value = imgui.input_text(label, value, imgui.InputTextFlags_.enter_returns_true.value)
        self._tip(tip)
        return value, entered

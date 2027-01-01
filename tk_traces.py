"""Keep Python write callbacks scoped to the Tk widget that uses them."""
import tkinter as tk


def on_destroy(owner, callback):
    """Only this widget has the tag. Toplevel bindings also see all children."""
    def release():
        owner.tk.call('bind', tag, '<Destroy>', '')
        callback()

    tag = owner.register(release)
    owner.bindtags((tag, *owner.bindtags()))
    owner.tk.call('bind', tag, '<Destroy>', tag)


def watch_write(owner, variable, callback):
    # Tcl stores variable traces independently of widget commands. A bound
    # method can otherwise keep a destroyed dialog and its interpreter alive.
    owned = getattr(owner, '_owned_write_traces', None)
    if owned is None:
        owned = owner._owned_write_traces = []

        def release():
            while owned:
                var, token = owned.pop()
                try:
                    var.trace_remove('write', token)
                except tk.TclError:
                    # A caller may already have removed this particular trace.
                    pass

        on_destroy(owner, release)
    token = variable.trace_add('write', callback)
    owned.append((variable, token))
    return token

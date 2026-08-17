"""Help formatting shared by every CLI in the package.

argparse wraps help text with :func:`textwrap.wrap` at its default settings,
and that splits on hyphens. In a package whose flags are *all* hyphenated the
result is actively misleading rather than merely ugly::

    --t1 T1               T1 DICOM series. Discovered from --data-
                          dir when omitted.
    --labels LABELS       Labelled volume. Defaults to the one mrsi-
                          segment cached under --out-dir.

``--data-dir`` and ``mrsi-segment`` are not two words. The Quick-Guide is
generated from this help text (see the archive's ``build/capture_help.py``), so
the same breaks were reaching the printed document, but the terminal had them
first and they were always wrong there too.
"""
import argparse
import textwrap


class NoHyphenBreak(argparse.HelpFormatter):
    """The default formatter, minus hyphen splitting."""

    def _split_lines(self, text, width):
        return textwrap.wrap(self._whitespace_matcher.sub(" ", text).strip(),
                             width, break_on_hyphens=False)


class NoHyphenBreakRawDescription(argparse.RawDescriptionHelpFormatter,
                                  NoHyphenBreak):
    """As above, keeping a module docstring's own line breaks.

    ``RawDescriptionHelpFormatter`` supplies ``_fill_text`` (leave the
    description alone) and ``NoHyphenBreak`` supplies ``_split_lines`` (wrap
    the per-option help), so the two compose without either overriding the
    other.
    """

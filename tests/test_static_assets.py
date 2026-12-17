"""Guards the Font Awesome purge (issue #180).

The app's only Font Awesome dependency is css/all.min.css, loaded by
index.html and login.html; that CSS in turn loads the webfonts/ files
via relative url() references. Everything else in the vendor bundle
(SVG trees, JS, SCSS, sprites, metadata) was unreferenced dead weight
and was deleted. This test fails if a deleted directory is reintroduced
or if the CSS starts pointing at a file that isn't tracked.
"""
import os
import re
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FA = os.path.join(ROOT, "static", "fontawesome-free-7.1.0-web")

DELETED_DIRS = ["svgs", "svgs-full", "js", "metadata", "scss",
                "sprites", "sprites-full"]


class FontAwesomePurgeTests(unittest.TestCase):
    def test_purged_directories_stay_gone(self):
        for d in DELETED_DIRS:
            self.assertFalse(
                os.path.exists(os.path.join(FA, d)),
                f"static/fontawesome-free-7.1.0-web/{d} was purged as "
                "unreferenced (issue #180) - re-adding it needs a "
                "decision, not a silent commit")

    def test_all_css_url_refs_exist(self):
        with open(os.path.join(FA, "css", "all.min.css"),
             encoding="utf-8") as f:
            css = f.read()
        refs = set(re.findall(r'url\((?:"|\'|)([^)"\']+)', css))
        self.assertTrue(refs, "all.min.css has no url() refs?")
        for ref in refs:
            target = os.path.normpath(os.path.join(FA, "css", ref))
            self.assertTrue(os.path.isfile(target),
                            f"all.min.css references missing file: {ref}")

    def test_pages_still_load_the_one_css_they_need(self):
        for page in ("templates/index.html", "templates/login.html"):
            with open(os.path.join(ROOT, page), encoding="utf-8") as f:
                html = f.read()
            self.assertIn("fontawesome-free-7.1.0-web/css/all.min.css", html)
            for d in DELETED_DIRS:
                self.assertNotIn(f"fontawesome-free-7.1.0-web/{d}/", html)


if __name__ == "__main__":
    unittest.main()

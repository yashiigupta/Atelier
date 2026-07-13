STATIC IMAGE ASSETS
===================

Served at /static/assets/... (backend/app/main.py mounts frontend/ at /static).

hero.avif  — the hero panel image on the Search Agent tab.
   Referenced by frontend/index.html as /static/assets/hero.avif.
   Best: a portrait or square fashion/editorial shot, 1200px+ on the short side.
   If it is missing or fails to load, index.html's onerror handler HIDES the
   element (this.style.display='none') and adds .img-empty to the parent.

Everything else — product photos, your uploaded reference image, the cropped
garment thumbnails — is loaded live at runtime and needs nothing here.

Note: this file previously said the required filename was `hero.jpg` and that a
missing image would show "a labelled gradient placeholder (no broken image)".
Both were wrong — the markup asks for hero.avif and the handler hides the
element rather than substituting a placeholder. Kept accurate here so the next
reader isn't debugging against documentation that describes different code.

// Drop or choose a photo, watch it fall into the bin, then send it to Python.
const form = document.querySelector(".uploader");
if (form) {
  const input = form.querySelector("input");
  const bin = form.querySelector(".bin");
  const photo = form.querySelector(".falling");
  form.querySelector(".send").hidden = true; // choosing a photo is enough

  input.onchange = () => {
    if (!input.files.length) return;
    photo.src = URL.createObjectURL(input.files[0]);
    photo.hidden = false;
    bin.classList.add("busy");
    form.querySelector(".bin-text b").textContent = "Looking…";
    form.querySelector(".bin-text span").textContent = "This takes a second or two";
    setTimeout(() => form.submit(), 700);
  };

  bin.ondragover = (event) => { event.preventDefault(); bin.classList.add("over"); };
  bin.ondragleave = () => bin.classList.remove("over");
  bin.ondrop = (event) => {
    event.preventDefault();
    bin.classList.remove("over");
    if (!event.dataTransfer.files.length) return;
    input.files = event.dataTransfer.files;
    input.onchange();
  };

  // Coming back with the browser's Back button should show an empty bin again.
  window.onpageshow = (event) => { if (event.persisted) location.reload(); };
}

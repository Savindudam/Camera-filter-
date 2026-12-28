/* ---------- FILTER PRESETS ---------- */

const FILTER_PRESETS = [
    { name:'Normal', value:'none', preview:'none' },
    { name:'Vintage', value:'sepia(0.5) contrast(1.2) brightness(0.9)', preview:'sepia(0.5)' },
    { name:'Cold', value:'hue-rotate(180deg) saturate(0.7)', preview:'hue-rotate(180deg)' },
    { name:'Warm', value:'hue-rotate(-30deg) saturate(1.3) brightness(1.1)', preview:'hue-rotate(-30deg)' },
    { name:'B&W', value:'grayscale(1) contrast(1.2)', preview:'grayscale(1)' },
    { name:'Dramatic', value:'contrast(1.5) brightness(0.8) saturate(1.2)', preview:'contrast(1.5)' },
    { name:'Dreamy', value:'blur(1px) brightness(1.2) saturate(1.3)', preview:'blur(1px)' },
    { name:'Retro', value:'sepia(0.3) contrast(1.1) hue-rotate(10deg)', preview:'sepia(0.3)' },
    { name:'Cyberpunk', value:'hue-rotate(270deg) saturate(1.5) contrast(1.3)', preview:'hue-rotate(270deg)' },
    { name:'Sunset', value:'hue-rotate(-20deg) saturate(1.5) brightness(1.1)', preview:'hue-rotate(-20deg)' }
];

/* ---------- FILTER STRING BUILDER ---------- */

// Combines the selected preset with the custom slider adjustments into one
// CSS `filter:` string. `presetValue` is one of FILTER_PRESETS[].value
// (or 'none'); `custom` is { brightness, contrast, saturation, blur }.
function buildFilterString(presetValue, custom) {
    let filterStr = presetValue === 'none' ? '' : presetValue;
    if (custom.brightness !== 100) filterStr += ` brightness(${custom.brightness}%)`;
    if (custom.contrast !== 100) filterStr += ` contrast(${custom.contrast}%)`;
    if (custom.saturation !== 100) filterStr += ` saturate(${custom.saturation}%)`;
    if (custom.blur > 0) filterStr += ` blur(${custom.blur}px)`;
    return filterStr;
}

/* ---------- FILTER UI ---------- */

// Populates #filterGrid with one tile per preset. Relies on globals
// declared in index.html: filterGrid, currentFilter, applyFilters.
function createFilterButtons() {
    FILTER_PRESETS.forEach(filter => {
        const item = document.createElement('div');
        item.className = 'filter-item';
        if (filter.value === 'none') item.classList.add('active');
        item.innerHTML = `
            <img src="https://picsum.photos/seed/${filter.name}/150/100.jpg" class="filter-preview" style="filter: ${filter.preview}">
            <div class="filter-name">${filter.name}</div>
        `;
        item.addEventListener('click', () => {
            document.querySelectorAll('.filter-item').forEach(i => i.classList.remove('active'));
            item.classList.add('active');
            currentFilter = filter.value;
            applyFilters();
        });
        filterGrid.appendChild(item);
    });
}

// Applies the current preset + custom slider values to the live <video>.
// Relies on globals: video, currentFilter, customFilters.
function applyFilters() {
    video.style.filter = buildFilterString(currentFilter, customFilters);
}

// Wires up the brightness / contrast / saturation / blur sliders.
// Relies on globals: customFilters, applyFilters.
function setupFilterSliders() {
    ['brightness','contrast','saturation','blur'].forEach(id => {
        const el = document.getElementById(id);
        el.addEventListener('input', e => {
            customFilters[id] = e.target.value;
            document.getElementById(id + 'Value').textContent = id === 'blur' ? `${e.target.value}px` : `${e.target.value}%`;
            applyFilters();
        });
    });
}

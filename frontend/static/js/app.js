/**
 * Anilao Reef Monitor - Frontend Application v0.2
 * FathomNet Megalodon + CLIP species classification
 */

const API_BASE = '';
let currentJobId = null;
let pollInterval = null;

// --- DOM Elements ---
const uploadArea = document.getElementById('upload-area');
const fileInput = document.getElementById('file-input');
const uploadProgress = document.getElementById('upload-progress');
const uploadProgressFill = document.getElementById('upload-progress-fill');
const uploadStatus = document.getElementById('upload-status');
const processingSection = document.getElementById('processing-section');
const processingProgressFill = document.getElementById('processing-progress-fill');
const processingStatus = document.getElementById('processing-status');
const framesProcessed = document.getElementById('frames-processed');
const framesTotal = document.getElementById('frames-total');
const resultsSection = document.getElementById('results-section');

// --- Upload Handling ---

uploadArea.addEventListener('click', () => fileInput.click());

uploadArea.addEventListener('dragover', (e) => {
    e.preventDefault();
    uploadArea.classList.add('dragover');
});

uploadArea.addEventListener('dragleave', () => {
    uploadArea.classList.remove('dragover');
});

uploadArea.addEventListener('drop', (e) => {
    e.preventDefault();
    uploadArea.classList.remove('dragover');
    if (e.dataTransfer.files.length > 0) handleFileUpload(e.dataTransfer.files[0]);
});

fileInput.addEventListener('change', () => {
    if (fileInput.files.length > 0) handleFileUpload(fileInput.files[0]);
});

async function handleFileUpload(file) {
    const validTypes = ['.mov', '.mp4', '.avi', '.mkv', '.webm'];
    const ext = '.' + file.name.split('.').pop().toLowerCase();
    if (!validTypes.includes(ext)) {
        alert(`Invalid file type: ${ext}. Supported: ${validTypes.join(', ')}`);
        return;
    }

    uploadProgress.hidden = false;
    uploadStatus.textContent = `Uploading ${file.name} (${(file.size / 1024 / 1024).toFixed(1)}MB)...`;

    const formData = new FormData();
    formData.append('file', file);

    try {
        const xhr = new XMLHttpRequest();
        xhr.upload.addEventListener('progress', (e) => {
            if (e.lengthComputable) {
                const pct = (e.loaded / e.total) * 100;
                uploadProgressFill.style.width = pct + '%';
                uploadStatus.textContent = `Uploading... ${pct.toFixed(0)}%`;
            }
        });

        const response = await new Promise((resolve, reject) => {
            xhr.onload = () => {
                if (xhr.status >= 200 && xhr.status < 300) resolve(JSON.parse(xhr.responseText));
                else reject(new Error(xhr.responseText));
            };
            xhr.onerror = () => reject(new Error('Upload failed'));
            xhr.open('POST', `${API_BASE}/api/upload`);
            xhr.send(formData);
        });

        uploadStatus.textContent = 'Upload complete! Processing started...';
        currentJobId = response.job_id;
        startPolling(currentJobId);
    } catch (err) {
        uploadStatus.textContent = `Upload failed: ${err.message}`;
    }
}

// --- Processing Status Polling ---

function startPolling(jobId) {
    processingSection.hidden = false;
    resultsSection.hidden = true;
    if (pollInterval) clearInterval(pollInterval);
    pollInterval = setInterval(() => pollJobStatus(jobId), 2000);
    pollJobStatus(jobId);
}

async function pollJobStatus(jobId) {
    try {
        const res = await fetch(`${API_BASE}/api/jobs/${jobId}`);
        const job = await res.json();

        const pct = (job.progress * 100).toFixed(0);
        processingProgressFill.style.width = pct + '%';
        framesProcessed.textContent = job.processed_frames;
        framesTotal.textContent = job.total_frames;

        if (job.status === 'processing') {
            processingStatus.textContent = `Analyzing with Megalodon + CLIP... ${pct}%`;
        } else if (job.status === 'completed') {
            clearInterval(pollInterval);
            processingStatus.textContent = 'Analysis complete!';
            processingProgressFill.style.width = '100%';
            await showResults(jobId);
        } else if (job.status === 'failed') {
            clearInterval(pollInterval);
            processingStatus.textContent = `Processing failed: ${job.error || 'Unknown error'}`;
            processingProgressFill.style.background = '#dc3545';
        }
    } catch (err) {
        console.error('Polling error:', err);
    }
}

// --- Results Display ---

async function showResults(jobId) {
    try {
        const res = await fetch(`${API_BASE}/api/jobs/${jobId}/results`);
        const results = await res.json();
        const pop = results.population_estimate;
        const speciesCounts = pop.species_counts || {};
        const diversity = pop.diversity_indices || {};

        // Summary cards
        document.getElementById('total-species').textContent = pop.total_species || Object.keys(speciesCounts).length;
        document.getElementById('total-organisms').textContent = pop.total_unique_organisms;
        document.getElementById('shannon-diversity').textContent = diversity.shannon_wiener || '-';

        // Processing time
        fetch(`${API_BASE}/api/jobs/${jobId}`).then(r => r.json()).then(job => {
            document.getElementById('processing-time').textContent = job.processing_time_sec + 's';
        });

        // Diversity section
        const divSection = document.getElementById('diversity-section');
        if (diversity.shannon_wiener !== undefined) {
            divSection.hidden = false;
            document.getElementById('diversity-interpretation').textContent = diversity.interpretation || '';
            document.getElementById('simpson-d').textContent = diversity.simpson || '-';
            document.getElementById('evenness').textContent = diversity.evenness || '-';
            document.getElementById('total-density').textContent = pop.total_density_per_sq_meter || '-';
        }

        // Conservation alerts
        const alerts = pop.conservation_alerts || [];
        const alertSection = document.getElementById('conservation-section');
        if (alerts.length > 0) {
            alertSection.hidden = false;
            document.getElementById('conservation-alerts').innerHTML = alerts.map(a => `
                <div class="alert-item alert-${a.status_code.toLowerCase()}">
                    <span class="alert-badge">${a.status_code}</span>
                    <strong>${a.species}</strong> (<em>${a.scientific_name}</em>) &mdash;
                    ${a.status_name}. ${a.count} individual(s) observed.
                    <p class="alert-note">${a.note}</p>
                </div>
            `).join('');
        } else {
            alertSection.hidden = true;
        }

        // Video
        document.getElementById('output-video').src = `${API_BASE}/api/jobs/${jobId}/video`;

        // Population table
        const tbody = document.getElementById('population-tbody');
        tbody.innerHTML = '';
        for (const [id, data] of Object.entries(speciesCounts)) {
            const row = document.createElement('tr');
            row.innerHTML = `
                <td><strong>${data.common_name || formatName(id)}</strong></td>
                <td><em>${data.scientific_name || '-'}</em></td>
                <td>${data.family || '-'}</td>
                <td>${data.unique_count}</td>
                <td>${data.maxn || '-'}</td>
                <td>${data.total_detections}</td>
                <td>${(data.avg_confidence * 100).toFixed(1)}%</td>
                <td><span class="trophic-badge trophic-${data.trophic_group}">${data.trophic_group || '-'}</span></td>
                <td><span class="status-badge ${getStatusClass(data.conservation_status)}">${data.conservation_status || '-'}</span></td>
            `;
            tbody.appendChild(row);
        }

        // Trophic analysis
        const trophic = pop.trophic_analysis;
        if (trophic && trophic.groups) {
            document.getElementById('trophic-section').hidden = false;
            const colors = {
                autotroph: '#32c832', herbivore: '#64ff64', planktivore: '#64c8ff',
                omnivore: '#ffc832', carnivore: '#ff5050', unknown: '#b4b4b4'
            };
            document.getElementById('trophic-bars').innerHTML = Object.entries(trophic.groups).map(([name, g]) => `
                <div class="trophic-row">
                    <span class="trophic-label">${name}</span>
                    <div class="trophic-bar-bg">
                        <div class="trophic-bar-fill" style="width:${(g.proportion * 100).toFixed(0)}%;background:${colors[name] || '#999'}"></div>
                    </div>
                    <span class="trophic-pct">${(g.proportion * 100).toFixed(0)}% (${g.total_individuals})</span>
                </div>
            `).join('');
            document.getElementById('trophic-assessment').textContent = trophic.assessment || '';
        }

        // Downloads
        document.getElementById('download-video-btn').href = `${API_BASE}/api/jobs/${jobId}/video`;
        document.getElementById('download-csv-btn').href = `${API_BASE}/api/jobs/${jobId}/csv`;
        document.getElementById('download-json-btn').href = `${API_BASE}/api/jobs/${jobId}/results`;

        // Methodology
        document.getElementById('methodology-text').textContent = pop.methodology || '';

        resultsSection.hidden = false;
        loadJobs();
    } catch (err) {
        console.error('Error loading results:', err);
    }
}

function formatName(name) {
    return name.replace(/_/g, ' ').replace(/\b\w/g, c => c.toUpperCase());
}

function getStatusClass(status) {
    return { CR: 'status-cr', EN: 'status-en', VU: 'status-vu', NT: 'status-nt', LC: 'status-lc' }[status] || 'status-ne';
}

// --- Jobs List ---

async function loadJobs() {
    try {
        const res = await fetch(`${API_BASE}/api/jobs`);
        const data = await res.json();
        const jobsList = document.getElementById('jobs-list');

        if (data.jobs.length === 0) {
            jobsList.innerHTML = '<p class="no-jobs">No previous analyses found.</p>';
            return;
        }

        jobsList.innerHTML = data.jobs.map(job => `
            <div class="job-item" onclick="loadJobResults('${job.job_id}')">
                <div>
                    <strong>Job ${job.job_id}</strong>
                    <span style="color:var(--text-muted);margin-left:8px;">
                        ${job.duration_sec}s video, ${job.total_frames} frames
                    </span>
                </div>
                <span class="job-status ${job.status}">${job.status}</span>
            </div>
        `).join('');
    } catch (err) {
        console.error('Error loading jobs:', err);
    }
}

async function loadJobResults(jobId) {
    currentJobId = jobId;
    const res = await fetch(`${API_BASE}/api/jobs/${jobId}`);
    const job = await res.json();
    if (job.status === 'completed') {
        processingSection.hidden = true;
        await showResults(jobId);
        window.scrollTo({ top: resultsSection.offsetTop - 20, behavior: 'smooth' });
    } else if (job.status === 'processing') {
        startPolling(jobId);
    }
}

// --- Initialize ---
document.addEventListener('DOMContentLoaded', () => { loadJobs(); });

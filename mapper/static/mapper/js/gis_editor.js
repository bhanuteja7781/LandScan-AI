/**
 * LandScan AI - Interactive Web-GIS Workstation Controller
 * Integrates Leaflet, Leaflet-Geoman vertex editing, real-time polling,
 * drag-and-drop GeoTIFF upload, toast notifications, and REST APIs.
 */

document.addEventListener("DOMContentLoaded", function () {
    // Initialize Lucide icons
    if (window.lucide) {
        lucide.createIcons();
    }

    // -------------------------------------------------------------
    // CSRF Token Helper
    // -------------------------------------------------------------
    function getCsrfToken() {
        let cookieValue = null;
        if (document.cookie && document.cookie !== "") {
            const cookies = document.cookie.split(";");
            for (let i = 0; i < cookies.length; i++) {
                const cookie = cookies[i].trim();
                if (cookie.substring(0, 10) === "csrftoken=") {
                    cookieValue = decodeURIComponent(cookie.substring(10));
                    break;
                }
            }
        }
        if (!cookieValue) {
            const input = document.querySelector("[name=csrfmiddlewaretoken]");
            if (input) cookieValue = input.value;
        }
        return cookieValue;
    }

    // -------------------------------------------------------------
    // Toast Notification System (Top-Center)
    // -------------------------------------------------------------
    const toastContainer = document.getElementById("toastContainer");

    function showToast(message, type = "info", duration = 3500) {
        if (!toastContainer) return;

        const toast = document.createElement("div");
        let borderColor = "border-slate-200";
        let iconName = "info";
        let iconColor = "text-sky-600";

        if (type === "success") {
            borderColor = "border-emerald-300";
            iconName = "check-circle-2";
            iconColor = "text-emerald-600";
        } else if (type === "warning") {
            borderColor = "border-amber-300";
            iconName = "alert-triangle";
            iconColor = "text-amber-600";
        } else if (type === "error") {
            borderColor = "border-red-300";
            iconName = "alert-circle";
            iconColor = "text-red-600";
        } else if (type === "loading") {
            borderColor = "border-emerald-300";
            iconName = "loader-2";
            iconColor = "text-emerald-600 animate-spin";
        }

        toast.className = `pointer-events-auto backdrop-blur-md bg-white/95 border ${borderColor} text-slate-900 text-xs font-medium px-4 py-2.5 rounded-full shadow-xl flex items-center gap-2 transition-all duration-300 opacity-0 translate-y-[-8px]`;
        toast.innerHTML = `<i data-lucide="${iconName}" class="w-4 h-4 ${iconColor} flex-shrink-0"></i><span>${message}</span>`;

        toastContainer.appendChild(toast);
        if (window.lucide) lucide.createIcons({ root: toast });

        requestAnimationFrame(() => {
            toast.classList.remove("opacity-0", "translate-y-[-8px]");
        });

        if (duration > 0) {
            setTimeout(() => {
                toast.classList.add("opacity-0", "translate-y-[-8px]");
                setTimeout(() => toast.remove(), 300);
            }, duration);
        }
        return toast;
    }

    // -------------------------------------------------------------
    // State Management
    // -------------------------------------------------------------
    let currentSurveyId = null;
    let currentBounds = null;
    let pollingTimer = null;
    let lastPolledStatus = null;

    let selectedLayer = null;
    let selectedParcelData = null;
    let isEditingVertices = false;
    let isSatelliteBase = true;
    let currentOverlayLayer = null;
    let currentOverlayOpacity = 0.92;

    // -------------------------------------------------------------
    // Map Initialization (Full-Bleed 100vw x 100vh)
    // -------------------------------------------------------------
    const map = L.map("map", {
        center: [20.5937, 78.9629],
        zoom: 5,
        zoomControl: false,
    });

    L.control.zoom({ position: "topright" }).addTo(map);

    const esriSatellite = L.tileLayer(
        "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
        {
            maxZoom: 20,
            attribution: "Tiles &copy; Esri",
        }
    ).addTo(map);

    const osmBase = L.tileLayer("https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png", {
        maxZoom: 19,
        attribution: "&copy; OpenStreetMap contributors",
    });

    // Basemap Toggle Pill Button
    const basemapToggleBtn = document.getElementById("basemapToggleBtn");
    const basemapToggleLabel = document.getElementById("basemapToggleLabel");
    basemapToggleBtn.addEventListener("click", function () {
        if (isSatelliteBase) {
            map.removeLayer(esriSatellite);
            map.addLayer(osmBase);
            basemapToggleLabel.innerText = "Street Map";
            isSatelliteBase = false;
        } else {
            map.removeLayer(osmBase);
            map.addLayer(esriSatellite);
            basemapToggleLabel.innerText = "Satellite";
            isSatelliteBase = true;
        }
    });

    // Live Cursor Coordinate Readout (Felt Style)
    const cursorCoordsEl = document.getElementById("cursorCoords");
    if (cursorCoordsEl) {
        map.on("mousemove", function (e) {
            const lat = e.latlng.lat;
            const lng = e.latlng.lng;
            const latDir = lat >= 0 ? "N" : "S";
            const lngDir = lng >= 0 ? "E" : "W";
            cursorCoordsEl.innerText = `${Math.abs(lat).toFixed(5)}° ${latDir}, ${Math.abs(lng).toFixed(5)}° ${lngDir}`;
        });
    }

    // Feature Layer Groups
    const overlayGroup = L.layerGroup().addTo(map);
    const parcelGroup = L.geoJSON(null, {
        style: styleFeature,
        onEachFeature: onEachFeatureHandler,
    }).addTo(map);
    const buildingGroup = L.geoJSON(null, {
        style: styleFeature,
        onEachFeature: onEachFeatureHandler,
    }).addTo(map);
    const roadGroup = L.geoJSON(null, {
        style: styleFeature,
        onEachFeature: onEachFeatureHandler,
    }).addTo(map);

    // -------------------------------------------------------------
    // Feature Styling & Plain-English Labels
    // -------------------------------------------------------------
    const FEATURE_LABELS = {
        PARCEL: "Land Plot",
        BUILDING: "Building",
        ROAD: "Road",
        OPEN_LAND: "Open Land",
    };

    function styleFeature(feature) {
        const props = feature.properties || {};
        const ftype = props.feature_type;
        const hasError = props.has_topology_error;

        if (hasError) {
            return {
                color: "#ef4444",
                weight: 3,
                dashArray: "6, 6",
                fillColor: "#ef4444",
                fillOpacity: 0.35,
            };
        }

        switch (ftype) {
            case "BUILDING":
                return {
                    color: "#f59e0b",
                    weight: 2,
                    fillColor: "#f59e0b",
                    fillOpacity: 0.48,
                };
            case "ROAD":
                return {
                    color: "#94a3b8",
                    weight: 2,
                    fillColor: "#64748b",
                    fillOpacity: 0.38,
                };
            case "PARCEL":
            default:
                return {
                    color: "#10b981",
                    weight: 2,
                    fillColor: "#10b981",
                    fillOpacity: 0.22,
                };
        }
    }

    // -------------------------------------------------------------
    // Feature Interaction & Bottom-Right Inspector Drawer
    // -------------------------------------------------------------
    function onEachFeatureHandler(feature, layer) {
        layer.on("click", function (e) {
            L.DomEvent.stopPropagation(e);
            selectFeature(layer, feature);
        });

        const props = feature.properties || {};
        const label = FEATURE_LABELS[props.feature_type] || "Feature";
        const areaFormatted = Math.round(props.area_sqm || 0).toLocaleString();
        layer.bindTooltip(
            `<div class="font-semibold text-white">${label} #${props.parcel_code || ""}</div>` +
            `<div class="text-emerald-400">${areaFormatted} m²</div>`,
            { sticky: true, className: "landscan-tooltip" }
        );
    }

    function selectFeature(layer, feature) {
        if (selectedLayer && isEditingVertices) {
            toggleVertexEdit(false);
        }
        if (selectedLayer && selectedLayer.setStyle) {
            selectedLayer.setStyle(styleFeature(selectedLayer.feature));
        }

        selectedLayer = layer;
        selectedParcelData = feature;

        if (layer.setStyle) {
            layer.setStyle({
                weight: 3.5,
                color: "#38bdf8",
                fillOpacity: 0.5,
            });
        }

        const props = feature.properties || {};
        const confPct = Math.round((props.confidence_score || 0) * 100);
        const areaRounded = Math.round(props.area_sqm || 0).toLocaleString();
        const perimRounded = Math.round(props.perimeter_m || 0).toLocaleString();

        const ftypeVal = props.feature_type || "PARCEL";
        document.getElementById("inspectorCodeBadge").innerText = `Plot #${props.parcel_code || "0000"}`;
        setFeatureTypeSelection(ftypeVal);
        document.getElementById("inspectorArea").innerText = `${areaRounded} m²`;
        const perimEl = document.getElementById("inspectorPerimeter");
        if (perimEl) perimEl.innerText = `${perimRounded} m`;
        document.getElementById("inspectorConfidence").innerText = `${confPct}%`;
        document.getElementById("inspectorConfidenceBar").style.width = `${confPct}%`;

        const topoBadge = document.getElementById("inspectorTopologyBadge");
        if (props.has_topology_error) {
            topoBadge.innerText = "Overlap Issue";
            topoBadge.className = "text-[10px] font-semibold px-2 py-0.5 rounded-full bg-red-50 text-red-700 border border-red-200";
        } else if (props.is_verified) {
            topoBadge.innerText = "Verified";
            topoBadge.className = "text-[10px] font-semibold px-2 py-0.5 rounded-full bg-emerald-50 text-emerald-700 border border-emerald-200";
        } else {
            topoBadge.innerText = "Clean";
            topoBadge.className = "text-[10px] font-semibold px-2 py-0.5 rounded-full bg-slate-100 text-slate-600 border border-slate-200";
        }

        document.getElementById("inspectorCard").classList.remove("hidden");
        if (window.lucide) lucide.createIcons();
    }

    function closeInspector() {
        if (selectedLayer) {
            if (isEditingVertices) toggleVertexEdit(false);
            if (selectedLayer.setStyle) selectedLayer.setStyle(styleFeature(selectedLayer.feature));
            selectedLayer = null;
            selectedParcelData = null;
        }
        document.getElementById("inspectorCard").classList.add("hidden");
    }

    document.getElementById("closeInspectorBtn").addEventListener("click", closeInspector);

    map.on("click", function () {
        if (selectedLayer && !isEditingVertices) {
            closeInspector();
        }
    });

    // -------------------------------------------------------------
    // Leaflet-Geoman Vertex Editing ("Adjust Corners")
    // -------------------------------------------------------------
    function toggleVertexEdit(enable) {
        if (!selectedLayer) return;
        isEditingVertices = enable;

        const btn = document.getElementById("toggleEditBtn");
        const btnText = document.getElementById("toggleEditBtnText");
        const helpBanner = document.getElementById("editingHelpBanner");

        if (isEditingVertices) {
            if (selectedLayer.pm) {
                selectedLayer.pm.enable({
                    allowSelfIntersection: false,
                    limitMarkersToCount: 35,
                    snappable: true,
                    snapDistance: 15,
                    hideMiddleMarkers: true,
                });
            }
            btn.className = "bg-amber-50 hover:bg-amber-100 text-amber-800 font-semibold text-xs py-2.5 px-3 rounded-full border border-amber-300 transition flex items-center justify-center gap-1.5";
            btnText.innerText = "Done Editing";
            helpBanner.classList.remove("hidden");
        } else {
            if (selectedLayer.pm) {
                selectedLayer.pm.disable();
            }
            btn.className = "bg-slate-100 hover:bg-slate-200 text-slate-800 font-semibold text-xs py-2.5 px-3 rounded-full border border-slate-200 transition flex items-center justify-center gap-1.5";
            btnText.innerText = "Edit Corners";
            helpBanner.classList.add("hidden");
        }
    }

    document.getElementById("toggleEditBtn").addEventListener("click", function () {
        toggleVertexEdit(!isEditingVertices);
    });

    // Approve & Save Parcel
    document.getElementById("saveParcelBtn").addEventListener("click", function () {
        if (!selectedLayer || !selectedParcelData) return;
        if (isEditingVertices) toggleVertexEdit(false);

        const parcelId = selectedParcelData.id;
        const updatedGeom = selectedLayer.toGeoJSON().geometry;
        const updatedType = document.getElementById("inspectorFeatureType").value;

        fetch(`/api/parcels/${parcelId}/`, {
            method: "PATCH",
            headers: {
                "Content-Type": "application/json",
                "X-CSRFToken": getCsrfToken(),
            },
            body: JSON.stringify({
                geometry: updatedGeom,
                feature_type: updatedType,
                is_verified: true,
            }),
        })
            .then((res) => {
                if (!res.ok) throw new Error("Failed to save boundary");
                return res.json();
            })
            .then((updatedFeature) => {
                selectedParcelData = updatedFeature;
                selectedLayer.feature = updatedFeature;
                selectFeature(selectedLayer, updatedFeature);
                showToast("Boundary saved & verified!", "success");
                fetchSurveyStatus(currentSurveyId, false);
            })
            .catch((err) => {
                showToast("Error saving boundary: " + err.message, "error");
            });
    });

    // Remove False Detection
    document.getElementById("deleteParcelBtn").addEventListener("click", function () {
        if (!selectedLayer || !selectedParcelData) return;
        const parcelId = selectedParcelData.id;

        fetch(`/api/parcels/${parcelId}/`, {
            method: "DELETE",
            headers: {
                "X-CSRFToken": getCsrfToken(),
            },
        })
            .then((res) => {
                if (res.status === 204) {
                    parcelGroup.removeLayer(selectedLayer);
                    buildingGroup.removeLayer(selectedLayer);
                    roadGroup.removeLayer(selectedLayer);
                    selectedLayer = null;
                    selectedParcelData = null;
                    document.getElementById("inspectorCard").classList.add("hidden");
                    showToast("False detection removed", "info");
                    fetchSurveyStatus(currentSurveyId, false);
                } else {
                    throw new Error("Delete failed");
                }
            })
            .catch((err) => showToast("Error removing detection: " + err.message, "error"));
    });

    // -------------------------------------------------------------
    // Survey Loading, Auto-Fit Bounds & Real-Time Polling
    // -------------------------------------------------------------
    function fitMapToBounds(bounds) {
        if (!bounds) return;
        map.fitBounds(bounds, { padding: [60, 60], maxZoom: 19 });
    }

    function computeFeatureLayerBounds() {
        const combined = L.latLngBounds();
        [parcelGroup, buildingGroup, roadGroup].forEach((grp) => {
            const b = grp.getBounds();
            if (b && b.isValid()) {
                combined.extend(b);
            }
        });
        return combined.isValid() ? combined : null;
    }

    document.getElementById("zoomToAreaBtn").addEventListener("click", function () {
        if (currentBounds) {
            fitMapToBounds(currentBounds);
        } else {
            const fallback = computeFeatureLayerBounds();
            if (fallback) {
                currentBounds = fallback;
                fitMapToBounds(currentBounds);
            } else {
                showToast("Select a completed scan first", "info");
            }
        }
    });

    document.getElementById("retryScanBtn").addEventListener("click", function () {
        if (!currentSurveyId) return;
        showToast("Retrying AI scan...", "loading", 2500);
        fetch(`/api/surveys/${currentSurveyId}/retry/`, {
            method: "POST",
            headers: {
                "X-CSRFToken": getCsrfToken(),
            },
        })
            .then((res) => {
                if (!res.ok) throw new Error("Retry failed");
                return res.json();
            })
            .then(() => {
                loadSurvey(currentSurveyId);
            })
            .catch((err) => showToast("Retry error: " + err.message, "error"));
    });

    function loadSurvey(surveyId) {
        if (!surveyId) return;
        currentSurveyId = surveyId;
        currentBounds = null;
        lastPolledStatus = null;
        closeInspector();

        overlayGroup.clearLayers();
        parcelGroup.clearLayers();
        buildingGroup.clearLayers();
        roadGroup.clearLayers();

        if (pollingTimer) {
            clearInterval(pollingTimer);
            pollingTimer = null;
        }

        fetchSurveyStatus(surveyId, true);
    }

    function fetchSurveyStatus(surveyId, shouldLoadVectors) {
        fetch(`/api/surveys/${surveyId}/status/`)
            .then((res) => {
                if (res.status === 401 || res.status === 403) {
                    window.location.href = "/login/";
                    throw new Error("Authentication required");
                }
                return res.json();
            })
            .then((data) => {
                updateUIWithStatus(data);

                if (data.status === "PENDING" || data.status === "PROCESSING") {
                    if (lastPolledStatus !== "PROCESSING") {
                        showToast("AI is mapping plots & buildings...", "loading", 2800);
                    }
                    lastPolledStatus = "PROCESSING";
                    if (!pollingTimer) {
                        pollingTimer = setInterval(() => fetchSurveyStatus(surveyId, true), 2000);
                    }
                } else {
                    if (pollingTimer) {
                        clearInterval(pollingTimer);
                        pollingTimer = null;
                    }
                    if (data.status === "COMPLETED") {
                        if (lastPolledStatus === "PROCESSING") {
                            showToast("Drone scan mapping complete!", "success");
                        }
                        lastPolledStatus = "COMPLETED";
                        if (shouldLoadVectors) {
                            loadSurveyFeatures(data);
                        }
                    } else if (data.status === "FAILED") {
                        lastPolledStatus = "FAILED";
                        showToast(data.error_message || "Scan processing failed", "error", 5000);
                    }
                }
            })
            .catch((err) => console.error("Status fetch error:", err));
    }

    function updateUIWithStatus(data) {
        document.getElementById("activeScanTitle").innerText = data.title || "Selected Scan";

        const badge = document.getElementById("surveyStatusBadge");
        const retryBtn = document.getElementById("retryScanBtn");
        badge.innerText = data.status === "COMPLETED" ? "Ready" : data.status;

        if (data.status === "COMPLETED") {
            badge.className = "text-[10px] font-semibold px-2.5 py-0.5 rounded-full bg-emerald-50 text-emerald-700 border border-emerald-200 flex-shrink-0";
            if (retryBtn) retryBtn.classList.add("hidden");
        } else if (data.status === "PROCESSING" || data.status === "PENDING") {
            badge.className = "text-[10px] font-semibold px-2.5 py-0.5 rounded-full bg-amber-50 text-amber-700 border border-amber-200 animate-pulse flex-shrink-0";
            if (retryBtn) retryBtn.classList.remove("hidden");
        } else {
            badge.className = "text-[10px] font-semibold px-2.5 py-0.5 rounded-full bg-red-50 text-red-700 border border-red-200 flex-shrink-0";
            if (retryBtn) retryBtn.classList.remove("hidden");
        }

        if (data.metrics) {
            document.getElementById("kpiParcels").innerText = data.metrics.total_parcels || 0;
            document.getElementById("kpiBuildings").innerText = data.metrics.total_buildings || 0;
            document.getElementById("kpiRoads").innerText = data.metrics.total_roads || 0;

            const conflicts = data.metrics.topology_conflicts || 0;
            const banner = document.getElementById("topologyStatusBanner");
            const bannerText = document.getElementById("topologyBannerText");
            const highlightBtn = document.getElementById("highlightConflictsBtn");

            if (conflicts === 0) {
                banner.className = "flex items-center justify-between gap-2 px-3 py-2.5 rounded-xl bg-emerald-50 border border-emerald-200 text-xs text-emerald-800";
                bannerText.innerText = "All boundaries valid";
                highlightBtn.classList.add("hidden");
            } else {
                banner.className = "flex items-center justify-between gap-2 px-3 py-2.5 rounded-xl bg-amber-50 border border-amber-200 text-xs text-amber-800";
                bannerText.innerText = `${conflicts} overlap${conflicts > 1 ? "s" : ""} flagged`;
                highlightBtn.classList.remove("hidden");
            }
        }
    }

    function loadSurveyFeatures(data) {
        if (data.bounds) {
            currentBounds = data.bounds;
            fitMapToBounds(currentBounds);
        }

        if (data.preview_url && data.bounds) {
            overlayGroup.clearLayers();
            currentOverlayLayer = L.imageOverlay(data.preview_url, data.bounds, { opacity: currentOverlayOpacity }).addTo(overlayGroup);
        } else {
            currentOverlayLayer = null;
        }

        fetch(`/api/surveys/${data.id}/parcels/`)
            .then((res) => res.json())
            .then((geojson) => {
                parcelGroup.clearLayers();
                buildingGroup.clearLayers();
                roadGroup.clearLayers();

                if (geojson && geojson.features) {
                    geojson.features.forEach((feat) => {
                        const ftype = feat.properties.feature_type;
                        if (ftype === "BUILDING") {
                            buildingGroup.addData(feat);
                        } else if (ftype === "ROAD") {
                            roadGroup.addData(feat);
                        } else {
                            parcelGroup.addData(feat);
                        }
                    });
                }

                if (!currentBounds) {
                    const fallback = computeFeatureLayerBounds();
                    if (fallback) {
                        currentBounds = fallback;
                        fitMapToBounds(currentBounds);
                    }
                }
            })
            .catch((err) => console.error("Error loading parcels:", err));
    }

    // Highlight Overlapping Issues
    document.getElementById("highlightConflictsBtn").addEventListener("click", function () {
        const conflictBounds = L.latLngBounds();
        let found = false;
        parcelGroup.eachLayer((layer) => {
            if (layer.feature && layer.feature.properties && layer.feature.properties.has_topology_error) {
                conflictBounds.extend(layer.getBounds());
                found = true;
            }
        });
        if (found) {
            map.fitBounds(conflictBounds, { padding: [100, 100], maxZoom: 20 });
            showToast("Zoomed to overlapping plot boundaries", "warning");
        }
    });

    // -------------------------------------------------------------
    // Custom Feature Type Dropdown (Inspector)
    // -------------------------------------------------------------
    const featureTypeInput = document.getElementById("inspectorFeatureType");
    const featureTypeBtn = document.getElementById("featureTypeDropdownBtn");
    const featureTypeMenu = document.getElementById("featureTypeDropdownMenu");
    const featureTypeLabel = document.getElementById("featureTypeDropdownLabel");
    const featureTypeWrapper = document.getElementById("featureTypeDropdownWrapper");

    function setFeatureTypeSelection(val) {
        if (!featureTypeInput) return;
        featureTypeInput.value = val;
        if (featureTypeLabel) {
            featureTypeLabel.innerText = FEATURE_LABELS[val] || "Land Plot";
        }
        document.querySelectorAll(".feature-option-btn").forEach((btn) => {
            const check = btn.querySelector(".feature-check");
            if (check) {
                if (btn.dataset.featureOption === val) check.classList.remove("hidden");
                else check.classList.add("hidden");
            }
        });
    }

    if (featureTypeBtn && featureTypeMenu) {
        featureTypeBtn.addEventListener("click", function (e) {
            e.stopPropagation();
            featureTypeMenu.classList.toggle("hidden");
        });
        document.querySelectorAll(".feature-option-btn").forEach((btn) => {
            btn.addEventListener("click", function () {
                setFeatureTypeSelection(this.dataset.featureOption);
                featureTypeMenu.classList.add("hidden");
            });
        });
        document.addEventListener("click", function (e) {
            if (featureTypeWrapper && !featureTypeWrapper.contains(e.target)) {
                featureTypeMenu.classList.add("hidden");
            }
        });
    }

    // -------------------------------------------------------------
    // Custom Active Survey Switcher Dropdown
    // -------------------------------------------------------------
    const surveySelect = document.getElementById("surveySelect");
    const surveyDropdownBtn = document.getElementById("surveyDropdownBtn");
    const surveyDropdownMenu = document.getElementById("surveyDropdownMenu");
    const surveyDropdownLabel = document.getElementById("surveyDropdownLabel");
    const surveyDropdownWrapper = document.getElementById("surveyDropdownWrapper");

    function bindSurveyOptionClick(btn) {
        btn.addEventListener("click", function () {
            const sid = this.dataset.surveyOption;
            const stitle = this.dataset.surveyTitle;
            selectSurveyOption(sid, stitle, true);
        });
    }

    function selectSurveyOption(surveyId, title, shouldLoad = false) {
        if (surveySelect) surveySelect.value = surveyId;
        if (surveyDropdownLabel && title) surveyDropdownLabel.innerText = title;
        if (surveyDropdownMenu) surveyDropdownMenu.classList.add("hidden");
        document.querySelectorAll(".survey-option-btn").forEach((btn) => {
            const check = btn.querySelector(".survey-check");
            if (check) {
                if (btn.dataset.surveyOption === surveyId) check.classList.remove("hidden");
                else check.classList.add("hidden");
            }
        });
        if (shouldLoad && surveyId) {
            loadSurvey(surveyId);
        }
    }

    if (surveyDropdownBtn && surveyDropdownMenu) {
        surveyDropdownBtn.addEventListener("click", function (e) {
            e.stopPropagation();
            surveyDropdownMenu.classList.toggle("hidden");
        });
        document.querySelectorAll(".survey-option-btn").forEach(bindSurveyOptionClick);
        document.addEventListener("click", function (e) {
            if (surveyDropdownWrapper && !surveyDropdownWrapper.contains(e.target)) {
                surveyDropdownMenu.classList.add("hidden");
            }
        });
    }

    if (surveySelect && surveySelect.value) {
        loadSurvey(surveySelect.value);
    }

    // -------------------------------------------------------------
    // Upload Modal with Drag & Drop
    // -------------------------------------------------------------
    const uploadModal = document.getElementById("uploadModal");
    const uploadForm = document.getElementById("uploadForm");
    const uploadFileInput = document.getElementById("uploadFile");
    const dropZone = document.getElementById("dropZone");
    const dropZoneFileName = document.getElementById("dropZoneFileName");
    const uploadProgressContainer = document.getElementById("uploadProgressContainer");

    function openUploadModal() {
        uploadModal.classList.remove("hidden");
        if (window.lucide) lucide.createIcons();
    }

    function closeUploadModal() {
        uploadModal.classList.add("hidden");
        uploadProgressContainer.classList.add("hidden");
    }

    document.getElementById("openUploadModalBtn").addEventListener("click", openUploadModal);
    const quickUploadTrigger = document.getElementById("quickUploadTrigger");
    if (quickUploadTrigger) quickUploadTrigger.addEventListener("click", openUploadModal);
    document.getElementById("closeUploadModalBtn").addEventListener("click", closeUploadModal);
    document.getElementById("cancelUploadBtn").addEventListener("click", closeUploadModal);

    dropZone.addEventListener("click", () => uploadFileInput.click());

    dropZone.addEventListener("dragover", (e) => {
        e.preventDefault();
        dropZone.classList.add("border-emerald-400", "bg-emerald-500/10");
    });

    dropZone.addEventListener("dragleave", () => {
        dropZone.classList.remove("border-emerald-400", "bg-emerald-500/10");
    });

    dropZone.addEventListener("drop", (e) => {
        e.preventDefault();
        dropZone.classList.remove("border-emerald-400", "bg-emerald-500/10");
        if (e.dataTransfer.files && e.dataTransfer.files.length > 0) {
            uploadFileInput.files = e.dataTransfer.files;
            dropZoneFileName.innerText = e.dataTransfer.files[0].name;
        }
    });

    uploadFileInput.addEventListener("change", function () {
        if (this.files && this.files.length > 0) {
            dropZoneFileName.innerText = this.files[0].name;
        }
    });

    uploadForm.addEventListener("submit", function (e) {
        e.preventDefault();
        const formData = new FormData(uploadForm);
        const uploadBtn = document.getElementById("uploadBtn");
        const uploadBtnText = document.getElementById("uploadBtnText");

        uploadBtn.disabled = true;
        uploadBtnText.innerText = "Uploading...";
        uploadProgressContainer.classList.remove("hidden");
        showToast("Uploading drone imagery...", "loading", 2500);

        fetch("/api/surveys/upload/", {
            method: "POST",
            headers: {
                "X-CSRFToken": getCsrfToken(),
            },
            body: formData,
        })
            .then((res) => {
                if (!res.ok) {
                    return res.json().then((errData) => {
                        throw new Error(errData.error || "Upload failed");
                    });
                }
                return res.json();
            })
            .then((newSurvey) => {
                uploadForm.reset();
                dropZoneFileName.innerText = "Drag & drop your .tif file here, or click to browse";
                uploadBtn.disabled = false;
                uploadBtnText.innerText = "Start Mapping";
                closeUploadModal();

                if (surveyDropdownMenu) {
                    const emptyMsg = surveyDropdownMenu.querySelector("div.text-slate-400");
                    if (emptyMsg) emptyMsg.remove();

                    const optBtn = document.createElement("button");
                    optBtn.type = "button";
                    optBtn.dataset.surveyOption = newSurvey.id;
                    optBtn.dataset.surveyTitle = newSurvey.title;
                    optBtn.className = "survey-option-btn w-full text-left px-3 py-2 rounded-lg text-xs text-slate-800 hover:bg-slate-100 transition flex items-center justify-between gap-2";
                    optBtn.innerHTML = `<span class="truncate font-medium">${newSurvey.title}</span><i data-lucide="check" class="survey-check w-3.5 h-3.5 text-emerald-600 flex-shrink-0"></i>`;
                    surveyDropdownMenu.prepend(optBtn);
                    if (window.lucide) lucide.createIcons({ root: optBtn });
                    bindSurveyOptionClick(optBtn);
                }

                selectSurveyOption(newSurvey.id, newSurvey.title, true);
            })
            .catch((err) => {
                showToast("Upload failed: " + err.message, "error", 4500);
                uploadBtn.disabled = false;
                uploadBtnText.innerText = "Start Mapping";
                uploadProgressContainer.classList.add("hidden");
            });
    });

    // -------------------------------------------------------------
    // User Profile Dropdown Menu
    // -------------------------------------------------------------
    const userMenuBtn = document.getElementById("userMenuBtn");
    const userMenuDropdown = document.getElementById("userMenuDropdown");
    const userMenuWrapper = document.getElementById("userMenuWrapper");

    if (userMenuBtn && userMenuDropdown) {
        userMenuBtn.addEventListener("click", function (e) {
            e.stopPropagation();
            userMenuDropdown.classList.toggle("hidden");
        });
        document.addEventListener("click", function (e) {
            if (userMenuWrapper && !userMenuWrapper.contains(e.target)) {
                userMenuDropdown.classList.add("hidden");
            }
        });
    }

    // -------------------------------------------------------------
    // Layer Visibility Toggles (iOS Switches)
    // -------------------------------------------------------------
    document.getElementById("layerOrthophoto").addEventListener("change", function () {
        if (this.checked) map.addLayer(overlayGroup);
        else map.removeLayer(overlayGroup);
    });

    const opacitySlider = document.getElementById("orthophotoOpacitySlider");
    const opacityValueLabel = document.getElementById("orthophotoOpacityValue");
    if (opacitySlider) {
        opacitySlider.addEventListener("input", function () {
            const pct = parseInt(this.value, 10);
            currentOverlayOpacity = pct / 100;
            if (opacityValueLabel) opacityValueLabel.innerText = `${pct}%`;
            if (currentOverlayLayer) {
                currentOverlayLayer.setOpacity(currentOverlayOpacity);
            }
        });
    }

    document.getElementById("layerParcels").addEventListener("change", function () {
        if (this.checked) map.addLayer(parcelGroup);
        else map.removeLayer(parcelGroup);
    });

    document.getElementById("layerBuildings").addEventListener("change", function () {
        if (this.checked) map.addLayer(buildingGroup);
        else map.removeLayer(buildingGroup);
    });

    document.getElementById("layerRoads").addEventListener("change", function () {
        if (this.checked) map.addLayer(roadGroup);
        else map.removeLayer(roadGroup);
    });

    // -------------------------------------------------------------
    // Download Dropdown & Export Triggers
    // -------------------------------------------------------------
    const downloadDropdownBtn = document.getElementById("downloadDropdownBtn");
    const downloadDropdownMenu = document.getElementById("downloadDropdownMenu");

    downloadDropdownBtn.addEventListener("click", function (e) {
        e.stopPropagation();
        downloadDropdownMenu.classList.toggle("hidden");
    });

    document.addEventListener("click", function (e) {
        if (!document.getElementById("downloadDropdownWrapper").contains(e.target)) {
            downloadDropdownMenu.classList.add("hidden");
        }
    });

    function triggerExport(format) {
        if (!currentSurveyId) {
            showToast("Please select a drone scan first", "warning");
            return;
        }
        downloadDropdownMenu.classList.add("hidden");
        showToast("Export downloaded", "success");
        window.location.href = `/api/surveys/${currentSurveyId}/export/?format=${format}`;
    }

    document.getElementById("exportGeoJsonBtn").addEventListener("click", () => triggerExport("geojson"));
    document.getElementById("exportShpBtn").addEventListener("click", () => triggerExport("shp"));
    document.getElementById("sidebarExportShpBtn").addEventListener("click", () => triggerExport("shp"));
});

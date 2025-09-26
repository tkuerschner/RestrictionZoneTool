import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import rasterio
from rasterio.windows import from_bounds
from rasterio.mask import mask
import geopandas as gpd
from shapely.geometry import box, Point
import os
import sys
from matplotlib.patches import Rectangle


class RiskMappingTool:
    def __init__(self, root):
        self.root = root
        self.root.title("Optimal Radius Assessment Tool")
        self.root.geometry("2200x1300")
        
        # Data storage
        self.borders_gdf = None
        self.borders_comm_gdf = None
        self.current_raster = None
        self.raster_paths = {
            5: "data/optimal_radius_map_Europe_14d_5_.tif",
            10: "data/optimal_radius_map_Europe_14d_10_.tif",
            15: "data/optimal_radius_map_Europe_14d_15_.tif"
        }
        
        # Selection variables
        self.selection_active = False
        self.selection_start = None
        self.selection_end = None
        self.selection_rect = None
        self.is_dragging = False
        self.current_bounds = None
        self.zoom_level = 0
        
        # UI state
        self.event_connections = []
        
        self.load_shapefiles()
        self.setup_ui()
        self.show_initial_view()

    def load_shapefiles(self):
        # Load the shapefile data
        try:
            # Get the correct base directory for both development and executable
            if getattr(sys, 'frozen', False):
                # Running as PyInstaller executable
                app_dir = sys._MEIPASS
            else:
                # Running as script
                app_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            
            borders_path = os.path.join(app_dir, "data", "borders.gpkg")
            borders_comm_path = os.path.join(app_dir, "data", "borders_comm.gpkg")
            
            if os.path.exists(borders_path):
                self.borders_gdf = gpd.read_file(borders_path)
            else:
                messagebox.showerror("Error", f"borders.gpkg not found at: {borders_path}")
                
            if os.path.exists(borders_comm_path):
                self.borders_comm_gdf = gpd.read_file(borders_comm_path)
            else:
                messagebox.showerror("Error", f"borders_comm.gpkg not found at: {borders_comm_path}")
                
        except Exception as e:
            messagebox.showerror("Error", f"Failed to load shapefiles: {str(e)}")

    def setup_ui(self):
        # Setup the user interface
        default_font = ('TkDefaultFont', 28)
        button_font = ('TkDefaultFont', 21, 'bold')
        combobox_font = ('TkDefaultFont', 24, 'normal')
        combobox_list_font = ('TkDefaultFont', 16, 'normal')
        
        style = ttk.Style()
        style.configure('Large.TButton', font=button_font)
        style.configure('Large.TLabel', font=default_font)
        
        style.configure('Large.TCombobox', 
                       font=combobox_font,
                       fieldbackground='white',
                       borderwidth=2,
                       relief='solid',
                       arrowsize=20,
                       padding=(10, 8))
        
        style.configure('Large.TCombobox.field', font=combobox_font)
        
        self.root.option_add('*TCombobox*Listbox.font', combobox_list_font)
        self.root.option_add('*TCombobox*font', combobox_font)
        
        main_frame = ttk.Frame(self.root, padding="20")
        main_frame.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        
        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(0, weight=1)
        main_frame.columnconfigure(1, weight=1)
        main_frame.rowconfigure(0, weight=1)
        
        control_frame = ttk.LabelFrame(main_frame, text="Controls", padding="30")
        control_frame.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S), padx=(0, 20))
        
        ttk.Label(control_frame, text="Area Selection:", style='Large.TLabel').grid(row=0, column=0, sticky=tk.W, pady=(0, 10))
        
        self.select_button = ttk.Button(control_frame, text="Enable Selection", 
                                       command=self.toggle_selection, width=25, style='Large.TButton')
        self.select_button.grid(row=1, column=0, sticky=tk.W, pady=(0, 20))
        
        ttk.Button(control_frame, text="Clear Selection", 
                  command=self.clear_selection, width=25, style='Large.TButton').grid(row=2, column=0, sticky=tk.W, pady=(0, 20))
        
        ttk.Label(control_frame, text="Navigation:", style='Large.TLabel').grid(row=3, column=0, sticky=tk.W, pady=(30, 10))
        
        self.zoom_button = ttk.Button(control_frame, text="Zoom to Selection", 
                                     command=self.zoom_to_selection, width=25, state="disabled", style='Large.TButton')
        self.zoom_button.grid(row=4, column=0, sticky=tk.W, pady=(0, 20))
        
        ttk.Button(control_frame, text="Reset View", 
                  command=self.reset_view, width=25, style='Large.TButton').grid(row=5, column=0, sticky=tk.W, pady=(0, 20))
        
        ttk.Label(control_frame, text="Radius Analysis:", style='Large.TLabel').grid(row=6, column=0, sticky=tk.W, pady=(30, 10))
        
        threshold_frame = ttk.Frame(control_frame)
        threshold_frame.grid(row=7, column=0, sticky=tk.W, pady=(0, 20))
        
        ttk.Label(threshold_frame, text="Risk Threshold:", style='Large.TLabel').grid(row=0, column=0, sticky=tk.W)
        
        self.threshold_var = tk.StringVar(value="5")
        self.threshold_combo = ttk.Combobox(threshold_frame, textvariable=self.threshold_var, 
                                           values=["5", "10", "15"], state="readonly", width=12, 
                                           style='Large.TCombobox', height=8, font=combobox_font)
        self.threshold_combo.grid(row=0, column=1, padx=(20, 0))
        
        self.threshold_combo.configure(font=combobox_font)
        
        self.show_raster_button = ttk.Button(control_frame, text="Show Radius Map", 
                                           command=self.show_risk_map, width=25, state="disabled", style='Large.TButton')
        self.show_raster_button.grid(row=8, column=0, sticky=tk.W, pady=(10, 20))
        
        ttk.Label(control_frame, text="Outputs:", style='Large.TLabel').grid(row=9, column=0, sticky=tk.W, pady=(30, 10))
        
        self.save_plot_button = ttk.Button(control_frame, text="Save Plot as PNG", 
                                          command=self.save_plot, width=25, state="disabled", style='Large.TButton')
        self.save_plot_button.grid(row=10, column=0, sticky=tk.W, pady=(0, 20))
        
        self.save_data_button = ttk.Button(control_frame, text="Save Data as CSV", 
                                          command=self.save_data, width=25, state="disabled", style='Large.TButton')
        self.save_data_button.grid(row=11, column=0, sticky=tk.W, pady=(0, 20))
        
        ttk.Separator(control_frame, orient='horizontal').grid(row=12, column=0, sticky=(tk.W, tk.E), pady=(30, 30))
        
        self.status_var = tk.StringVar(value="Ready - Load data to begin")
        status_label = ttk.Label(control_frame, textvariable=self.status_var, 
                               foreground="blue", style='Large.TLabel', wraplength=400)
        status_label.grid(row=13, column=0, sticky=tk.W, pady=(0, 30))
        
        self.info_var = tk.StringVar(value="Zoom level: Country borders")
        info_label = ttk.Label(control_frame, textvariable=self.info_var, 
                              foreground="green", font=('TkDefaultFont', 24), wraplength=400)
        info_label.grid(row=14, column=0, sticky=tk.W, pady=(0, 30))
        
        ttk.Button(control_frame, text="Exit", command=self.exit_application, 
                  width=25, style='Large.TButton').grid(row=15, column=0, sticky=tk.W, pady=(20, 0))
        
        ttk.Button(control_frame, text="About", command=self.show_about, 
                  width=25, style='Large.TButton').grid(row=16, column=0, sticky=tk.W, pady=(10, 0))
        
        map_frame = ttk.LabelFrame(main_frame, text="Optimal Radius Assessment Map", padding="30")
        map_frame.grid(row=0, column=1, sticky=(tk.W, tk.E, tk.N, tk.S))
        map_frame.columnconfigure(0, weight=1)
        map_frame.rowconfigure(0, weight=1)
        
        self.fig, self.ax = plt.subplots(figsize=(16, 12))
        self.canvas = FigureCanvasTkAgg(self.fig, map_frame)
        self.canvas.get_tk_widget().grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        
        self.connect_mouse_events()

    def show_initial_view(self):
        # Show initial view with borders
        if self.borders_gdf is not None:
            self.ax.clear()
            
            self.borders_gdf.plot(ax=self.ax, facecolor='lightblue', edgecolor='darkblue', 
                                 alpha=0.7, linewidth=0.5)
            
            self.ax.set_title("Optimal Radius Assessment Tool - Country Borders\n(Enable selection to choose analysis area)", 
                             fontsize=28)
            self.ax.set_xlabel("Longitude", fontsize=28)
            self.ax.set_ylabel("Latitude", fontsize=28)
            self.ax.tick_params(axis='both', which='major', labelsize=24)
            self.ax.grid(True, alpha=0.3)
            
            bounds = self.borders_gdf.total_bounds
            margin = 0.05 * max(bounds[2] - bounds[0], bounds[3] - bounds[1])
            self.ax.set_xlim(bounds[0] - margin, bounds[2] + margin)
            self.ax.set_ylim(bounds[1] - margin, bounds[3] + margin)
            
            self.canvas.draw()
            self.status_var.set("Ready - Enable selection to choose area")
            self.info_var.set("Zoom level: Country borders")
        else:
            self.status_var.set("Error - Could not load border data")

    def toggle_selection(self):
        # Toggle selection mode
        self.selection_active = not self.selection_active
        if self.selection_active:
            self.select_button.config(text="Disable Selection")
            self.status_var.set("Selection active - Click and drag to select area")
        else:
            self.select_button.config(text="Enable Selection")
            self.status_var.set("Selection disabled")

    def clear_selection(self):
        # Clear current selection
        if self.selection_rect:
            try:
                self.selection_rect.remove()
            except (ValueError, AttributeError):
                pass
            self.selection_rect = None
        
        self.selection_start = None
        self.selection_end = None
        self.is_dragging = False
        self.current_bounds = None
        
        self.zoom_button.config(state="disabled")
        self.show_raster_button.config(state="disabled")
        
        self.canvas.draw()
        self.status_var.set("Selection cleared")

    def reset_view(self):
        # Reset to initial view
        if self.selection_rect:
            try:
                self.selection_rect.remove()
            except (ValueError, AttributeError):
                pass
            self.selection_rect = None
        
        self.selection_start = None
        self.selection_end = None
        self.is_dragging = False
        self.current_bounds = None
        
        if hasattr(self, 'colorbar'):
            try:
                self.colorbar.remove()
            except (ValueError, AttributeError):
                pass
            delattr(self, 'colorbar')
        
        self.zoom_level = 0
        self.show_initial_view()

    def zoom_to_selection(self):
        # Zoom to selected area and show commune borders
        if not self.current_bounds:
            messagebox.showwarning("Warning", "No area selected")
            return
        
        if self.borders_comm_gdf is None:
            messagebox.showerror("Error", "Commune borders not loaded")
            return
        
        try:
            self.zoom_level += 1
            
            minx, miny, maxx, maxy = self.current_bounds
            selection_box = box(minx, miny, maxx, maxy)
            
            mask_gdf = self.borders_comm_gdf.cx[minx:maxx, miny:maxy]
            
            if mask_gdf.empty:
                messagebox.showwarning("Warning", "No commune data found in selected area")
                return
            
            self.ax.clear()
            self.selection_rect = None
            
            mask_gdf.plot(ax=self.ax, facecolor='lightgreen', edgecolor='darkgreen', 
                         alpha=0.7, linewidth=0.5)
            
            margin = 0.02 * max(maxx - minx, maxy - miny)
            self.ax.set_xlim(minx - margin, maxx + margin)
            self.ax.set_ylim(miny - margin, maxy + margin)
            
            self.ax.set_title(f"Optimal Radius Assessment - Commune Level (Zoom {self.zoom_level})\n"
                             f"Communes in selected area: {len(mask_gdf)}", fontsize=29)
            self.ax.set_xlabel("Longitude", fontsize=28)
            self.ax.set_ylabel("Latitude", fontsize=28)
            self.ax.tick_params(axis='both', which='major', labelsize=24)
            self.ax.grid(True, alpha=0.3)
            
            self.show_raster_button.config(state="normal")
            
            self.canvas.draw()
            
            self.status_var.set(f"Zoomed to selected area - {len(mask_gdf)} communes shown")
            self.info_var.set(f"Zoom level {self.zoom_level}: Commune borders")
            
        except Exception as e:
            messagebox.showerror("Error", f"Failed to zoom to selection: {str(e)}")

    def show_risk_map(self):
        # Display risk raster for selected area and threshold
        if not self.current_bounds:
            messagebox.showwarning("Warning", "No area selected")
            return
        
        try:
            threshold = int(self.threshold_var.get())
            
            original_bounds = self.current_bounds
            minx, miny, maxx, maxy = original_bounds
            
            if getattr(sys, 'frozen', False):
                # Running as PyInstaller executable
                app_dir = sys._MEIPASS
            else:
                # Running as script
                app_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            
            raster_path = os.path.join(app_dir, self.raster_paths[threshold])
            
            if not os.path.exists(raster_path):
                messagebox.showerror("Error", f"Raster file not found: {raster_path}")
                return
            
            with rasterio.open(raster_path) as src:
                if any(np.isnan([minx, miny, maxx, maxy])) or any(np.isinf([minx, miny, maxx, maxy])):
                    messagebox.showerror("Error", "Invalid selection bounds")
                    return
                
                if minx >= maxx or miny >= maxy:
                    messagebox.showerror("Error", "Invalid selection area (zero or negative size)")
                    return
                
                current_xlim = self.ax.get_xlim()
                current_ylim = self.ax.get_ylim()
                
                if src.crs and src.crs != 'EPSG:4326':
                    try:
                        from rasterio.warp import transform_bounds
                        minx_proj, miny_proj, maxx_proj, maxy_proj = transform_bounds(
                            'EPSG:4326', src.crs, minx, miny, maxx, maxy
                        )
                        
                        if any(np.isnan([minx_proj, miny_proj, maxx_proj, maxy_proj])) or any(np.isinf([minx_proj, miny_proj, maxx_proj, maxy_proj])):
                            minx_proj, miny_proj, maxx_proj, maxy_proj = minx, miny, maxx, maxy
                        
                    except Exception as transform_error:
                        minx_proj, miny_proj, maxx_proj, maxy_proj = minx, miny, maxx, maxy
                else:
                    minx_proj, miny_proj, maxx_proj, maxy_proj = minx, miny, maxx, maxy
                
                raster_bounds = src.bounds
                if (maxx_proj < raster_bounds.left or minx_proj > raster_bounds.right or 
                    maxy_proj < raster_bounds.bottom or miny_proj > raster_bounds.top):
                    messagebox.showwarning("Warning", 
                        f"Selected area does not intersect with raster data.\n"
                        f"Selection: {minx_proj:.3f}, {miny_proj:.3f}, {maxx_proj:.3f}, {maxy_proj:.3f}\n"
                        f"Raster: {raster_bounds.left:.3f}, {raster_bounds.bottom:.3f}, {raster_bounds.right:.3f}, {raster_bounds.top:.3f}")
                    return
                
                minx_clipped = max(minx_proj, raster_bounds.left)
                miny_clipped = max(miny_proj, raster_bounds.bottom)
                maxx_clipped = min(maxx_proj, raster_bounds.right)
                maxy_clipped = min(maxy_proj, raster_bounds.top)
                
                if minx_clipped >= maxx_clipped or miny_clipped >= maxy_clipped:
                    messagebox.showwarning("Warning", "Selected area too small or outside raster bounds")
                    return
                
                if hasattr(self, 'colorbar'):
                    try:
                        self.colorbar.remove()
                        delattr(self, 'colorbar')
                    except:
                        pass
                
                try:
                    window = from_bounds(minx_clipped, miny_clipped, maxx_clipped, maxy_clipped, src.transform)
                    
                    if (np.isnan(window.col_off) or np.isnan(window.row_off) or 
                        np.isnan(window.width) or np.isnan(window.height) or
                        window.width <= 0 or window.height <= 0):
                        raise ValueError("Invalid window with NaN or zero dimensions")
                    
                    window = rasterio.windows.Window(
                        col_off=int(max(0, window.col_off)),
                        row_off=int(max(0, window.row_off)),
                        width=int(min(window.width, src.width - int(max(0, window.col_off)))),
                        height=int(min(window.height, src.height - int(max(0, window.row_off))))
                    )
                    
                    if window.width <= 0 or window.height <= 0:
                        raise ValueError("Window has zero or negative dimensions")
                    
                    raster_data = src.read(1, window=window)
                    
                    common_nodata_values = [src.nodata, -9999, -32768, -32767, 9999, 32767, np.nan]
                    if src.nodata is not None:
                        common_nodata_values.insert(0, src.nodata)
                    
                    valid_mask = np.ones(raster_data.shape, dtype=bool)
                    
                    for nodata_val in common_nodata_values:
                        if nodata_val is not None and not np.isnan(nodata_val):
                            valid_mask &= (raster_data != nodata_val)
                        elif np.isnan(nodata_val):
                            valid_mask &= ~np.isnan(raster_data)
                    
                    valid_data = raster_data[valid_mask]
                    if len(valid_data) > 0:
                        p1, p99 = np.percentile(valid_data, [1, 99])
                        reasonable_range = p99 - p1
                        
                        if reasonable_range > 1000:
                            p5, p95 = np.percentile(valid_data, [5, 95])
                            outlier_threshold = 10 * (p95 - p5)
                            median_val = np.median(valid_data)
                            
                            extreme_mask = (np.abs(raster_data - median_val) > outlier_threshold)
                            valid_mask &= ~extreme_mask
                    
                    raster_data_masked = np.ma.masked_where(~valid_mask, raster_data)
                    
                    if np.sum(valid_mask) == 0:
                        messagebox.showwarning("Warning", "No valid data in selected area (all NoData)")
                        return
                    
                    valid_data = raster_data[valid_mask]
                    vmin, vmax = np.min(valid_data), np.max(valid_data)
                    vmean = np.mean(valid_data)
                    
                    window_bounds = rasterio.windows.bounds(window, src.transform)
                    
                    self.ax.clear()
                    
                    if src.crs and src.crs != 'EPSG:4326':
                        extent = [minx, maxx, miny, maxy]
                    else:
                        extent = [window_bounds[0], window_bounds[2], window_bounds[1], window_bounds[3]]
                    
                    cmap = plt.cm.RdYlBu_r
                    cmap.set_bad(color='lightgray', alpha=0.3)
                    
                    im = self.ax.imshow(raster_data_masked, extent=extent, 
                                       cmap=cmap, alpha=0.8, origin='upper',
                                       vmin=vmin, vmax=vmax)
                    
                    if self.borders_comm_gdf is not None:
                        mask_gdf = self.borders_comm_gdf.cx[minx:maxx, miny:maxy]
                        if not mask_gdf.empty:
                            mask_gdf.plot(ax=self.ax, facecolor='none', edgecolor='black', 
                                         linewidth=0.5, alpha=0.7)
                    
                    margin = 0.01 * max(maxx - minx, maxy - miny)
                    final_xlim = (minx - margin, maxx + margin)
                    final_ylim = (miny - margin, maxy + margin)
                    
                    self.ax.set_xlim(final_xlim)
                    self.ax.set_ylim(final_ylim)
                    
                    self.ax.set_title(f"Optimal restricted zone radius - Risk threshold {threshold}", 
                                     fontsize=28)
                    self.ax.set_xlabel("Longitude", fontsize=28)
                    self.ax.set_ylabel("Latitude", fontsize=28)
                    self.ax.tick_params(axis='both', which='major', labelsize=24)
                    
                    self.fig.subplots_adjust(right=0.85)
                    
                    try:
                        self.colorbar = self.fig.colorbar(im, ax=self.ax, label='Optimal radius [km]', 
                                                        shrink=0.8, pad=0.05, aspect=30)
                        self.colorbar.ax.tick_params(labelsize=20)
                        self.colorbar.set_label('Optimal radius [km]', fontsize=24)
                    except:
                        self.colorbar = self.fig.colorbar(im, ax=self.ax, label='Optimal radius [km]', 
                                                        shrink=0.7, pad=0.1)
                        self.colorbar.ax.tick_params(labelsize=20)
                        self.colorbar.set_label('Optimal radius [km]', fontsize=24)
                    
                    self.ax.set_xlim(final_xlim)
                    self.ax.set_ylim(final_ylim)
                    
                    self.save_plot_button.config(state="normal")
                    self.save_data_button.config(state="normal")
                    
                    self.current_raster_data = raster_data_masked
                    self.current_extent = extent
                    
                    self.canvas.draw()
                    
                    self.status_var.set(f"Optimal radius map displayed - Threshold: {threshold}")
                    self.info_var.set(f"Risk Threshold {threshold}")
                    
                except Exception as window_error:
                    self._fallback_raster_display(src, minx, miny, maxx, maxy, minx_proj, miny_proj, maxx_proj, maxy_proj, threshold)
                
        except Exception as e:
            messagebox.showerror("Error", f"Failed to display risk map: {str(e)}")
            import traceback
            traceback.print_exc()

    def _fallback_raster_display(self, src, minx, miny, maxx, maxy, minx_proj, miny_proj, maxx_proj, maxy_proj, threshold):
        # Fallback method for displaying raster
        try:
            if hasattr(self, 'colorbar'):
                try:
                    self.colorbar.remove()
                    delattr(self, 'colorbar')
                except:
                    pass
            
            full_raster = src.read(1)
            
            height, width = src.shape
            transform = src.transform
            
            try:
                col_min, row_max = ~transform * (minx_proj, miny_proj)
                col_max, row_min = ~transform * (maxx_proj, maxy_proj)
                
                col_min = max(0, min(width-1, int(col_min)))
                col_max = max(col_min+1, min(width, int(col_max)))
                row_min = max(0, min(height-1, int(row_min)))
                row_max = max(row_min+1, min(height, int(row_max)))
                
            except Exception as coord_error:
                col_min, col_max = width//4, 3*width//4
                row_min, row_max = height//4, 3*height//4
            
            if col_min >= col_max or row_min >= row_max:
                messagebox.showwarning("Warning", "Cannot determine valid pixel coordinates for selected area")
                return
            
            subset_raster = full_raster[row_min:row_max, col_min:col_max]
            
            if subset_raster.size == 0:
                messagebox.showwarning("Warning", "No raster data in selected area")
                return
            
            common_nodata_values = [src.nodata, -9999, -32768, -32767, 9999, 32767, np.nan]
            if src.nodata is not None:
                common_nodata_values.insert(0, src.nodata)
            
            valid_mask = np.ones(subset_raster.shape, dtype=bool)
            
            for nodata_val in common_nodata_values:
                if nodata_val is not None and not np.isnan(nodata_val):
                    valid_mask &= (subset_raster != nodata_val)
                elif np.isnan(nodata_val):
                    valid_mask &= ~np.isnan(nodata_val)
            
            valid_data = subset_raster[valid_mask]
            if len(valid_data) > 0:
                p1, p99 = np.percentile(valid_data, [1, 99])
                reasonable_range = p99 - p1
                
                if reasonable_range > 1000:
                    p5, p95 = np.percentile(valid_data, [5, 95])
                    outlier_threshold = 10 * (p95 - p5)
                    median_val = np.median(valid_data)
                    
                    extreme_mask = (np.abs(subset_raster - median_val) > outlier_threshold)
                    valid_mask &= ~extreme_mask
            
            subset_raster_masked = np.ma.masked_where(~valid_mask, subset_raster)
            
            if np.sum(valid_mask) == 0:
                messagebox.showwarning("Warning", "No valid data in selected area")
                return
            
            valid_data = subset_raster[valid_mask]
            vmin, vmax = np.min(valid_data), np.max(valid_data)
            
            self.ax.clear()
            
            cmap = plt.cm.RdYlBu_r
            cmap.set_bad(color='lightgray', alpha=0.3)
            
            im = self.ax.imshow(subset_raster_masked, extent=[minx, maxx, miny, maxy], 
                               cmap=cmap, alpha=0.8, origin='upper',
                               vmin=vmin, vmax=vmax)
            
            if self.borders_comm_gdf is not None:
                mask_gdf = self.borders_comm_gdf.cx[minx:maxx, miny:maxy]
                if not mask_gdf.empty:
                    mask_gdf.plot(ax=self.ax, facecolor='none', edgecolor='black', 
                                 linewidth=0.5, alpha=0.7)
            
            margin = 0.01 * max(maxx - minx, maxy - miny)
            final_xlim = (minx - margin, maxx + margin)
            final_ylim = (miny - margin, maxy + margin)
            
            self.ax.set_xlim(final_xlim)
            self.ax.set_ylim(final_ylim)
            
            self.ax.set_title(f"Optimal restricted zone radius - Threshold {threshold}", 
                             fontsize=28)
            self.ax.set_xlabel("Longitude", fontsize=28)
            self.ax.set_ylabel("Latitude", fontsize=28)
            self.ax.tick_params(axis='both', which='major', labelsize=24)
            
            self.fig.tight_layout()
            
            try:
                cbar_ax = self.fig.add_axes([0.92, 0.2, 0.02, 0.6])
                self.colorbar = self.fig.colorbar(im, cax=cbar_ax, label='Optimal radius [km]')
                self.colorbar.ax.tick_params(labelsize=20)
                self.colorbar.set_label('Optimal radius [km]', fontsize=24)
            except:
                self.colorbar = self.fig.colorbar(im, ax=self.ax, label='Optimal radius [km]', shrink=0.8)
                self.colorbar.ax.tick_params(labelsize=20)
                self.colorbar.set_label('Optimal radius [km]', fontsize=24)
            
            self.ax.set_xlim(final_xlim)
            self.ax.set_ylim(final_ylim)
            
            self.save_plot_button.config(state="normal")
            self.save_data_button.config(state="normal")
            
            self.current_raster_data = subset_raster_masked
            self.current_extent = [minx, maxx, miny, maxy]
            
            self.canvas.draw()
            
            self.status_var.set(f"Optimal radius map displayed (fallback) - Threshold: {threshold}")
            self.info_var.set(f"Risk Threshold {threshold}")
            
        except Exception as fallback_error:
            messagebox.showerror("Error", f"Both primary and fallback raster display methods failed: {fallback_error}")

    def save_plot(self):
        # Save current plot as PNG
        if not hasattr(self, 'current_raster_data') or self.current_raster_data is None:
            messagebox.showwarning("Warning", "No Optimal radius map to save. Please display an optimal radius map first.")
            return
        
        file_path = filedialog.asksaveasfilename(
            title="Save plot as PNG",
            defaultextension=".png",
            filetypes=[("PNG files", "*.png"), ("All files", "*.*")]
        )
        
        if file_path:
            try:
                self.fig.savefig(file_path, dpi=300, bbox_inches='tight', 
                               facecolor='white', edgecolor='none')
                messagebox.showinfo("Success", f"Plot saved to {file_path}")
                self.status_var.set(f"Plot saved: {os.path.basename(file_path)}")
            except Exception as e:
                messagebox.showerror("Error", f"Failed to save plot: {str(e)}")

    def save_data(self):
        # Save current raster data as CSV
        if not hasattr(self, 'current_raster_data') or self.current_raster_data is None:
            messagebox.showwarning("Warning", "No Optimal radius map data to save. Please display an optimal radius map first.")
            return
        
        file_path = filedialog.asksaveasfilename(
            title="Save data as CSV",
            defaultextension=".csv",
            filetypes=[("CSV files", "*.csv"), ("All files", "*.*")]
        )
        
        if file_path:
            try:
                extent = self.current_extent
                raster_data = self.current_raster_data
                
                minx, maxx, miny, maxy = extent
                height, width = raster_data.shape
                
                x_coords = np.linspace(minx, maxx, width)
                y_coords = np.linspace(maxy, miny, height)
                
                X, Y = np.meshgrid(x_coords, y_coords)
                
                x_flat = X.flatten()
                y_flat = Y.flatten()
                
                if np.ma.is_masked(raster_data):
                    data_flat = raster_data.compressed()
                    mask_flat = ~raster_data.mask.flatten()
                    x_valid = x_flat[mask_flat]
                    y_valid = y_flat[mask_flat]
                else:
                    data_flat = raster_data.flatten()
                    valid_mask = ~np.isnan(data_flat)
                    x_valid = x_flat[valid_mask]
                    y_valid = y_flat[valid_mask]
                    data_flat = data_flat[valid_mask]
                
                df = pd.DataFrame({
                    'longitude': x_valid,
                    'latitude': y_valid,
                    'optimal_radius_km': data_flat
                })
                
                df = df.sort_values(['latitude', 'longitude']).reset_index(drop=True)
                
                df.to_csv(file_path, index=False, float_format='%.6f')
                
                messagebox.showinfo("Success", 
                                  f"Data saved to {file_path}\n"
                                  f"Exported {len(df)} data points")
                self.status_var.set(f"Data saved: {os.path.basename(file_path)} ({len(df)} points)")
                
            except Exception as e:
                messagebox.showerror("Error", f"Failed to save data: {str(e)}")
                import traceback
                traceback.print_exc()

    def on_press(self, event):
        # Handle mouse press events
        if not self.selection_active or event.inaxes != self.ax:
            return
        
        if self.selection_rect:
            try:
                self.selection_rect.remove()
            except (ValueError, AttributeError):
                pass
            self.selection_rect = None
        
        self.selection_start = (event.xdata, event.ydata)
        self.selection_end = None
        self.is_dragging = True
        self.status_var.set("Dragging to select area...")

    def on_motion(self, event):
        # Handle mouse motion events
        if not self.selection_active or not self.selection_start or not self.is_dragging or event.inaxes != self.ax:
            return
        
        if self.selection_rect:
            try:
                self.selection_rect.remove()
            except (ValueError, AttributeError):
                pass
        
        x1, y1 = self.selection_start
        x2, y2 = event.xdata, event.ydata
        
        width = x2 - x1
        height = y2 - y1
        
        self.selection_rect = Rectangle((x1, y1), width, height, 
                                       fill=False, edgecolor='red', 
                                       linewidth=2, linestyle='--')
        self.ax.add_patch(self.selection_rect)
        self.canvas.draw_idle()

    def on_release(self, event):
        # Handle mouse release events
        if not self.selection_active or not self.selection_start or not self.is_dragging or event.inaxes != self.ax:
            return
        
        self.selection_end = (event.xdata, event.ydata)
        self.is_dragging = False
        
        x1, y1 = self.selection_start
        x2, y2 = self.selection_end
        
        minx, maxx = min(x1, x2), max(x1, x2)
        miny, maxy = min(y1, y2), max(y1, y2)
        
        self.current_bounds = (minx, miny, maxx, maxy)
        
        if self.selection_rect:
            try:
                self.selection_rect.remove()
            except (ValueError, AttributeError):
                pass
        
        self.selection_rect = Rectangle((minx, miny), maxx - minx, maxy - miny, 
                                       fill=False, edgecolor='red', 
                                       linewidth=2, linestyle='-')
        self.ax.add_patch(self.selection_rect)
        self.canvas.draw()
        
        self.zoom_button.config(state="normal")
        
        self.status_var.set(f"Area selected: {minx:.3f}, {miny:.3f} to {maxx:.3f}, {maxy:.3f}")

    def connect_mouse_events(self):
        # Connect mouse event handlers
        self.disconnect_mouse_events()
        
        self.event_connections.append(self.canvas.mpl_connect('button_press_event', self.on_press))
        self.event_connections.append(self.canvas.mpl_connect('motion_notify_event', self.on_motion))
        self.event_connections.append(self.canvas.mpl_connect('button_release_event', self.on_release))

    def disconnect_mouse_events(self):
        # Disconnect mouse event handlers
        for connection_id in self.event_connections:
            try:
                self.canvas.mpl_disconnect(connection_id)
            except:
                pass
        self.event_connections.clear()

    def exit_application(self):
        # Exit the application
        self.root.quit()

    def show_about(self):
        # Show about information
        about_message = (
            "Optimal Radius Assessment Tool\n"
            "Version 1.0\n"
            "2025\n\n"
            "© Tobias Kuerschner & Elodie Wielgus\n" 
            "Bavarian Forest National Park\n\n"
            "Data Sources & Attribution:\n"
            "• Administrative boundaries:\n"
            "  © EuroGeographics for the administrative boundaries\n"
            "  https://ec.europa.eu/eurostat/web/gisco/geodata/administrative-units\n\n"
            "Usage:\n"
            "1. Enable selection and draw a rectangle on the map\n"
            "2. Zoom to your selected area\n"
            "3. Choose a risk threshold\n"
            "4. Display the optimal radius map\n"
            "5. Save plots or export data as needed\n\n"
        )
        
        about_window = tk.Toplevel(self.root)
        about_window.title("About - Optimal Radius Assessment Tool")
        about_window.geometry("600x650")
        about_window.resizable(True, True)

        about_window.transient(self.root)
        about_window.grab_set()

        main_frame = ttk.Frame(about_window, padding="20")
        main_frame.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        
        about_window.columnconfigure(0, weight=1)
        about_window.rowconfigure(0, weight=1)
        main_frame.columnconfigure(0, weight=1)
        main_frame.rowconfigure(0, weight=1)

        text_frame = ttk.Frame(main_frame)
        text_frame.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S), pady=(0, 20))
        text_frame.columnconfigure(0, weight=1)
        text_frame.rowconfigure(0, weight=1)
        
        text_widget = tk.Text(text_frame, wrap=tk.WORD, font=('TkDefaultFont', 14), 
                             height=20, width=60, bg='white', relief='sunken', bd=2)
        text_widget.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))

        scrollbar = ttk.Scrollbar(text_frame, orient=tk.VERTICAL, command=text_widget.yview)
        scrollbar.grid(row=0, column=1, sticky=(tk.N, tk.S))
        text_widget.config(yscrollcommand=scrollbar.set)

        text_widget.insert(tk.END, about_message)
        text_widget.config(state=tk.DISABLED)  

        close_button = ttk.Button(main_frame, text="Close", 
                                 command=about_window.destroy, 
                                 style='Large.TButton')
        close_button.grid(row=1, column=0, pady=(10, 0))


def main():
    root = tk.Tk()
    app = RiskMappingTool(root)
    root.mainloop()


if __name__ == "__main__":
    main()
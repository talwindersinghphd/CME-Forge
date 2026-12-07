"""Cached camera projections of the same deformed volume and magnetic curves."""

from .shape_models import reference_scale
import numpy as np
from PIL import Image, ImageDraw
from astropy import units as u
from astropy.coordinates import SkyCoord
from sunpy.coordinates import frames
from matplotlib.collections import LineCollection
from matplotlib.image import AxesImage

from .deformation import SOLAR_RADIUS_CM, native_to_hgs, reference_mesh
from .field_rendering import colored_paths
from .outline_uncertainty import surface_faces
from .shape_io import signature
from .wcs_projection import pixel_coordinates


def project_hgs(points_hgs_rsun, image, date):
    """HGS Rsun -> this instrument's native image pixels, retaining NaN gaps."""
    points = np.asarray(points_hgs_rsun, dtype=float)
    if points.ndim < 2 or points.shape[-1] != 3:
        raise ValueError('Use HGS Cartesian points with a final dimension of three.')
    flat = points.reshape(-1, 3)
    finite = np.isfinite(flat).all(axis=1)
    pixels = np.full((len(flat), 2), np.nan)
    if np.any(finite):
        coordinates = SkyCoord(*(flat[finite].T*SOLAR_RADIUS_CM*u.cm),
            frame=frames.HeliographicStonyhurst, obstime=date, representation_type='cartesian')
        pixels[finite] = np.column_stack(pixel_coordinates(image, coordinates))
    return pixels.reshape(points.shape[:-1]+(2,))


def projected_shell_rgba(pixels, faces, image_shape, resolution=1024):
    """Raster union of projected triangles; opacity is applied once to the union.

    This visual mask preserves holes in the projection and does not replace the
    independently configured silhouette scoring or observation intensities.
    """
    height, width = image_shape
    scale = max(1., max(height, width)/float(resolution))
    raster = Image.new('L', (int(np.ceil(width/scale)), int(np.ceil(height/scale))), 0)
    draw = ImageDraw.Draw(raster)
    triangles = np.asarray(pixels)[np.asarray(faces)[:, (0, 1, 2, 0, 2, 3)]].reshape(-1, 3, 2)
    for triangle in triangles:
        if np.isfinite(triangle).all():
            draw.polygon([tuple(point) for point in (triangle+.5)/scale], fill=255)
    mask = np.asarray(raster)
    rgba = np.zeros(mask.shape+(4,), dtype=np.uint8)
    rgba[:, :, :3] = [229, 139, 71]
    rgba[:, :, 3] = mask
    return rgba


class CoronagraphLayers:
    def __init__(self, shape_panel):
        self.shape, self.gui = shape_panel, shape_panel.gui
        self.shell_artists, self.wire_artists, self.field_artists = [], [], []
        self.projected_fields = {}
        self._geometry_key = self._field_key = None

    def clear_field(self):
        for artist in self.field_artists:
            artist.remove()
        self.field_artists.clear()
        self.projected_fields.clear()
        self._field_key = None
        magnetic = getattr(getattr(self.gui, '_deformation', None), 'magnetic', None)
        if magnetic is not None:
            magnetic.refresh_availability()
        self.gui._figure.canvas.draw_idle()

    def set_shape(self, parameters, deformation):
        key = signature(dict(reference=parameters, deformation=deformation.to_dict()))
        if key == self._geometry_key:
            return
        self.clear_field()
        for artist in self.shell_artists+self.wire_artists:
            artist.remove()
        self.shell_artists.clear()
        self.wire_artists.clear()
        self._geometry_key = None
        reference = reference_mesh(parameters, 10, 24, 48)
        # Keep the filled projection smooth, with the same wire grid as the 3D view.
        wire_reference = reference_mesh(parameters, 6, 12, 24)
        surface_count = len(reference)
        reference = np.concatenate([reference, wire_reference])
        points = deformation.evaluate(reference, reference_scale(parameters)) @ native_to_hgs(parameters).T
        faces = surface_faces((10+24)*2-3, 48)
        for image, axes in zip(self.gui._images, self.gui._axes):
            pixels, wire_pixels = np.split(project_hgs(points, image, self.gui._date), [surface_count])
            rgba = projected_shell_rgba(pixels, faces, image.data.shape)
            height, width = image.data.shape
            artist = AxesImage(axes, origin='lower', extent=(-.5, width-.5, -.5, height-.5),
                               interpolation='bilinear', zorder=1.2)
            artist.set_data(rgba)
            axes.add_image(artist)
            self.shell_artists.append(artist)
            rings = wire_pixels.reshape(33, 24, 2)
            wires = LineCollection(list(rings)+list(np.swapaxes(rings, 0, 1)),
                colors='#b65c16', linewidths=.55, zorder=2.1, transform=axes.transData)
            axes.add_collection(wires, autolim=False)
            self.wire_artists.append(wires)
        self._geometry_key = key
        self.apply_view()

    def set_field(self, result, norm):
        # Generation can finish before the first debounced shape refresh. Build
        # that geometry first so the later refresh does not clear the new lines.
        self.set_shape(self.gui.get_params_dict(), self.shape.model)
        if result['key'] == self._field_key:
            return
        self.clear_field()
        data = result['preview']
        strength = np.linalg.norm(data['field_hgs_gauss'], axis=2)*1e5
        for index, (image, axes) in enumerate(zip(self.gui._images, self.gui._axes)):
            pixels = project_hgs(data['points_hgs_rsun'], image, self.gui._date)
            self.projected_fields[index] = pixels
            # Reuse the 3D color grouping with zero display z; keep all finite edges.
            paths, values = colored_paths(np.pad(pixels, ((0, 0), (0, 0), (0, 1))), strength, norm, levels=64)
            collection = LineCollection([path[:, :2] for path in paths],
                cmap='viridis', norm=norm, linewidths=.7, zorder=3, transform=axes.transData)
            collection.set_array(values)
            axes.add_collection(collection, autolim=False)
            self.field_artists.append(collection)
        self._field_key = result['key']
        self.gui._deformation.magnetic.refresh_availability()
        self.apply_view()

    def apply_view(self):
        view = self.gui._view_controls
        for artist in self.shell_artists:
            artist.set_visible(view.enabled('projected_shell'))
            artist.set_alpha(view.opacity.value()/100)
        for artist in self.wire_artists:
            artist.set_visible(view.enabled('projected_shell'))
            artist.set_alpha(min(.9, view.opacity.value()/100*4))
        for artist in self.field_artists:
            artist.set_visible(view.enabled('projected_field_lines'))
        self.gui._figure.canvas.draw_idle()

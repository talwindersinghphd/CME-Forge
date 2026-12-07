"""Preserve annotations and visible solar regions when an image grid changes."""
from copy import deepcopy
import hashlib
import json

import numpy as np

from .distance_metric import ProjectedDistance
from .outline_spline import OutlineSpline


class ImageRegistration:
    def __init__(self, source, target):
        self.identity = source.data.shape == target.data.shape and dict(source.meta) == dict(target.meta)
        self.source, self.target = ProjectedDistance(source), ProjectedDistance(target)
        self.matrix = self.offset = None
        if self.identity:
            self.matrix, self.offset = np.eye(2), np.zeros(2)
            return
        height, width = source.data.shape
        anchors = np.array([[0., 0.], [width-1., 0.], [0., height-1.]])
        mapped = self.exact(anchors)
        matrix = np.column_stack(((mapped[1]-mapped[0])/(width-1),
                                  (mapped[2]-mapped[0])/(height-1)))
        checks = np.array([[width-1., height-1.], [(width-1)/2, (height-1)/2],
                           [(width-1)/3, (height-1)/4]])
        if np.allclose(checks @ matrix.T + mapped[0], self.exact(checks), rtol=0, atol=1e-6):
            self.matrix, self.offset = matrix, mapped[0]

    def exact(self, points):
        return self.target.pixels(self.source.transform(points))

    def points(self, points):
        points = np.asarray(points, dtype=float)
        if not len(points):
            return points.copy()
        if self.identity:
            return points.copy()
        return points @ self.matrix.T + self.offset if self.matrix is not None else self.exact(points)

    def tangents(self, points, tangents):
        if self.matrix is not None:
            return np.asarray(tangents) @ self.matrix.T
        # General off-centre WCS: transform derivatives as vectors, with no
        # translation. The common Sun-centred TAN grids use the exact affine path.
        points, tangents = np.asarray(points), np.asarray(tangents)
        columns = []
        for delta in ([.01, 0.], [0., .01]):
            columns.append((self.exact(points + delta) - self.exact(points - delta)) / .02)
        return columns[0] * tangents[:, :1] + columns[1] * tangents[:, 1:]

    def limits(self, limits, region=None):
        if self.identity:
            return deepcopy(limits)
        x, y = limits['xlim'], limits['ylim']
        corners = (self.target.pixels(region) if region is not None else
                   self.points([[x[0], y[0]], [x[0], y[1]], [x[1], y[0]], [x[1], y[1]]]))
        result = {}
        for axis, values, column in [('xlim', x, 0), ('ylim', y, 1)]:
            pair = [float(corners[:, column].min()), float(corners[:, column].max())]
            result[axis] = pair if values[0] < values[1] else pair[::-1]
        return result


def transfer_annotations(source, source_images, target_images, target_payload):
    """Keep all tiers, spline derivatives, display settings and the reference."""
    if source.get('views') != target_payload['views'] or len(source_images) != len(target_images):
        raise ValueError('Outline transfer requires the same ordered observation views.')
    payload = deepcopy({key: value for key, value in source.items() if not key.startswith('_')})
    registrations = [ImageRegistration(a, b) for a, b in zip(source_images, target_images)]
    for key in ('images', 'observations', 'views', 'distance_geometry', 'epoch_utc'):
        payload[key] = deepcopy(target_payload[key])
    tiers = payload.get('tier_outlines')
    if tiers is None:
        tiers = {str(view): {'1': [arc]} for view, arc in payload.get('outlines', {}).items() if len(arc)}
        payload['tier_outlines'] = tiers
    source_tiers = source.get('tier_outlines', tiers)
    for view, groups in tiers.items():
        registration = registrations[int(view)]
        for tier, arcs in groups.items():
            specs = payload.get('outline_splines', {}).get(str(view), {}).get(str(tier), [])
            for index, points in enumerate(arcs):
                if not len(points):
                    continue
                if index < len(specs) and len(points) >= 2:
                    curve = OutlineSpline.from_dict(points, specs[index])
                    specs[index] = dict(curve.to_dict(), tangents=registration.tangents(curve.points, curve.tangents).tolist())
                arcs[index] = registration.points(points).tolist()
    if payload.get('format') == 'gcs-outlines-v1':
        payload['outlines'] = {view: groups['1'][0] for view, groups in tiers.items()}
    if payload.get('outline_source_points') is not None:
        for view, groups in payload['outline_source_points'].items():
            for tier, arcs in groups.items():
                groups[tier] = [registrations[int(view)].points(arc).tolist() if len(arc) else [] for arc in arcs]
    if payload.get('image_limits') is not None:
        regions = payload.get('image_regions_rsun')
        if regions is None:
            regions = []
            for reg, limits in zip(registrations, payload['image_limits']):
                x, y = limits['xlim'], limits['ylim']
                regions.append(reg.source.transform(np.array([[x[0],y[0]],[x[0],y[1]],[x[1],y[0]],[x[1],y[1]]])).tolist())
        payload['image_limits'] = [reg.limits(limits, region) for reg, limits, region in zip(registrations, payload['image_limits'], regions)]
        payload['image_regions_rsun'] = regions
    registration = deepcopy(source.get('outline_registration') or {})
    registration.update(method='sun_plane_wcs', unit='R_sun',
                        source_outline_sha256=hashlib.sha256(json.dumps(source_tiers, sort_keys=True).encode()).hexdigest(),
                        previous_image_times=[str(image.date) for image in source_images],
                        current_image_times=[str(image.date) for image in target_images])
    registration.setdefault('original_image_times', [str(image.date) for image in source_images])
    payload['outline_registration'] = registration
    return payload


def image_view_state(gui):
    """Retain a canonical solar region until the user changes that view's zoom."""
    limits = [dict(xlim=list(axes.get_xlim()), ylim=list(axes.get_ylim())) for axes in gui._axes]
    previous = getattr(gui, '_registered_image_view', None)
    regions = []
    for i, (image, values) in enumerate(zip(gui._images, limits)):
        if (previous is not None and np.allclose(list(values.values()), list(previous[0][i].values()), rtol=0, atol=1e-8)):
            regions.append(deepcopy(previous[1][i]))
        else:
            x, y = values['xlim'], values['ylim']
            regions.append(ProjectedDistance(image).transform(np.array([[x[0],y[0]],[x[0],y[1]],[x[1],y[0]],[x[1],y[1]]])).tolist())
    return limits, regions


def restore_image_limits(gui, limits, regions=None):
    if limits is None:
        return
    if len(limits) != len(gui._axes):
        raise ValueError('Saved image zoom must match the observation views.')
    for axes, values in zip(gui._axes, limits):
        axes.set_xlim(values['xlim'])
        axes.set_ylim(values['ylim'])
    gui._figure_toolbars[0].reset_history()
    gui._registered_image_view = deepcopy((limits, regions)) if regions is not None else None
    gui._figure.canvas.draw_idle()


def recover_annotations(event, frame, destination):
    """Read the newest nonempty compatible trace set without editing its files."""
    from dataclasses import replace
    from sunpy.map import Map
    from .event_config import frame_fingerprint, parse_views
    from .shape_models import model_kind
    root = event.output_directory / 'frames' / frame.key
    folders = [root, *root.glob('image_variants/*')]
    candidates = sorted((folder for folder in folders if folder != destination and
                         (folder / 'manual_traces.json').is_file() and (folder / 'images.npz').is_file()),
                        key=lambda folder: (folder / 'manual_traces.json').stat().st_mtime_ns, reverse=True)
    def base(views):
        return tuple(replace(view, image_mode='nearest', interpolation_model=None, enhancement_model=None) for view in views)
    for folder in candidates:
        payload = json.loads((folder / 'manual_traces.json').read_text())
        nonempty = any(len(arc) for groups in payload.get('tier_outlines', {}).values()
                       for arcs in groups.values() for arc in arcs) or any(len(arc) for arc in payload.get('outlines', {}).values())
        if not nonempty or model_kind(payload['reference']) != event.model:
            continue
        with np.load(folder / 'images.npz', allow_pickle=False) as cache:
            observations = json.loads(str(cache['observations']))
            views = parse_views([observation['view'] for observation in observations])
            if base(views) != base(frame.views) or str(cache['fingerprint']) != frame_fingerprint(replace(frame, views=views)):
                continue
            images = [Map(cache['data_' + str(i)], json.loads(str(cache['metadata_' + str(i)])),
                          mask=cache['mask_' + str(i)].copy() if 'mask_' + str(i) in cache else None)
                      for i in range(len(views))]
        identity = [dict(spacecraft=view.spacecraft, date=str(image.date), shape=list(image.data.shape),
                         data_sha256=hashlib.sha256(np.ascontiguousarray(image.data).tobytes()).hexdigest(),
                         metadata={str(key): str(value) for key, value in image.meta.items()})
                    for view, image in zip(views, images)]
        if payload.get('images') != identity:
            continue
        return payload, images, folder
    return None

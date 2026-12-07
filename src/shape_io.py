"""Versioned geometry-only interchange and portable surface previews.

Exports native reference/deformed points, exact map coefficients, orientation,
Jacobian samples, epoch, solar-radius conversion, fits, tolerances and provenance.
There are no magnetic variables in this geometry contract. The magnetic_field
module supplies optional, self-contained companion files. Neither contract is
yet read directly by the current HelioCubed executable.
"""

from .shape_models import (is_cone, copy_parameters, public_parameters, cone_parameters,
                           reference_scale, CONE_POLICY, CONE_SOURCE)
import json
import hashlib
from pathlib import Path
import numpy as np
from .deformation import Deformation, native_to_hgs, reference_mesh, SOLAR_RADIUS_CM
from .outline_uncertainty import surface_faces

SHAPE_FORMAT='gcs-deformable-shape-v1'
CONE_SHAPE_FORMAT='dgcs-cone-shape-v1'


def normalize_epoch(value):
    from .event_config import utc_datetime,utc_string
    return utc_string(utc_datetime(value))


def json_value(value):
    if isinstance(value,np.ndarray):return value.tolist()
    if isinstance(value,np.generic):return value.item()
    raise TypeError('Cannot serialize '+type(value).__name__)


def write_json(path,payload):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_name(path.name+'.pending')
    temporary.write_text(json.dumps(payload,indent=2,default=json_value,allow_nan=False)+'\n')
    temporary.replace(path)


def signature(data):
    return hashlib.sha256(json.dumps(data,sort_keys=True,default=json_value,allow_nan=False).encode()).hexdigest()


def export_shape(folder,parameters,deformation,date,provenance=None,fit=None,ensemble=None,
                 straight=20,front=48,circle=96):
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    date=normalize_epoch(date)
    parameters=copy_parameters(parameters)
    parameters['lon']%=360
    bound=deformation.validate()
    reference=reference_mesh(parameters,straight,front,circle)
    deformed,J=deformation.evaluate(reference,reference_scale(parameters),jacobian=True)
    R=native_to_hgs(parameters)
    hgs_ref=reference @ R.T;hgs=deformed @ R.T
    jac_hgs=np.einsum('ij,njk,lk->nil',R,J,R)
    faces=surface_faces((straight+front)*2-3,circle)
    triangles=faces[:,[0,1,2,0,2,3]].reshape(-1,3)
    cross=np.cross(hgs[triangles[:,1]]-hgs[triangles[:,0]],hgs[triangles[:,2]]-hgs[triangles[:,0]])
    triangles=triangles[np.linalg.norm(cross,axis=1)>parameters['height']**2*1e-13]
    np.savez_compressed(folder/'shape.npz',reference_native_rsun=reference,deformed_native_rsun=deformed,
                        reference_hgs_cm=hgs_ref*SOLAR_RADIUS_CM,deformed_hgs_cm=hgs*SOLAR_RADIUS_CM,
                        deformation_jacobian_native=J,deformation_jacobian_hgs=jac_hgs,
                        jacobian_determinant=np.linalg.det(J),surface_triangles=triangles,
                        native_to_hgs=R,coefficients=deformation.coefficients)
    # Legacy ASCII VTK is directly readable by ParaView and has explicit physical coordinates.
    with (folder/'surface.vtk').open('w') as stream:
        stream.write('# vtk DataFile Version 3.0\nGCS_deformable geometry only; HGS Cartesian cm\nASCII\nDATASET POLYDATA\n')
        stream.write('POINTS {} double\n'.format(len(hgs)))
        np.savetxt(stream,hgs*SOLAR_RADIUS_CM,fmt='%.15g')
        stream.write('POLYGONS {} {}\n'.format(len(triangles),len(triangles)*4))
        np.savetxt(stream,np.column_stack([np.full(len(triangles),3),triangles]),fmt='%d')
    payload=dict(format=SHAPE_FORMAT,geometry_only=True,epoch_utc=date,
                 reference_gcs=public_parameters(parameters),deformation=deformation.to_dict(),
                 coordinate_frame='HeliographicStonyhurst',solar_radius_cm=SOLAR_RADIUS_CM,
                 native_axes='GCS Python native: z outward before orientation; see native_to_hgs matrix',
                 native_to_hgs=R.tolist(),native_reference_box_rsun=[[-parameters['height'],parameters['height']],
                     [-parameters['height'],parameters['height']],[0,parameters['height']]],
                 map_definition='x_native_deformed = x_native_reference + H * sum_ijk c_ijk B_i(u) B_j(v) B_k(w); u=(x/H+1)/2, v=(y/H+1)/2, w=z/H',
                 map_direction='reference_to_deformed',jacobian_definition='d(x_deformed)/d(x_reference); unitless',
                 validity=dict(global_displacement_derivative_bound=bound,
                     certified_min_singular_value=1-bound,certified_min_jacobian_determinant=(1-bound)**3,
                     note='Injectivity certified on reference box by ||D displacement|| < 1; reference GCS sections must not overlap.'),
                 reference_geometry='Classic Python GCS section mesh, including original cone/front junctions. It is not silently replaced by the smoothed GCSTube used by HelioCubed.',
                 rooted_endpoints='Both mathematical legs terminate at the Sun center. This point is degenerate; physical simulation use must exclude the solar interior.',
                 magnetic_field='This file contains geometry only. Optional magnetic_field.json and field_lines.npz companions prescribe a field from user-supplied fluxes, handedness and polarity. Magnetic properties are not inferred from the outlines; HelioCubed integration remains separate.',
                 files=dict(arrays='shape.npz',surface='surface.vtk'),
                 mesh=dict(straight=straight,front=front,circle=circle,vertices=len(hgs),triangles=len(triangles)),
                 provenance=provenance or {},fit=fit,compatible_ensemble=ensemble)
    if is_cone(parameters):
        scale = reference_scale(parameters)
        payload.update(format=CONE_SHAPE_FORMAT, model='cone', reference_cone=public_parameters(parameters),
            reference_geometry='SWPC/PyCAT axisymmetric Bernoulli lemniscate; rho/H = tan(half_angle)*sqrt(beta(z/H)), beta^2+(1+2p^2)*beta+p^2*(p^2-1)=0.',
            reference_geometry_policy=CONE_POLICY, reference_source=CONE_SOURCE,
            deformation_scale_rsun=scale,
            native_axes='Cone native: z along propagation, x/y span circular sections; see native_to_hgs.',
            native_reference_box_rsun=[[-scale,scale],[-scale,scale],[0,scale]],
            map_definition='F(q)=q+S*sum(c_ijk*B_i((qx/S+1)/2)*B_j((qy/S+1)/2)*B_k(qz/S)); S=deformation_scale_rsun',
            rooted_endpoints='The reference volume has one Sun-center root and one rounded axial tip. Solar-interior clipping is a downstream domain choice.',
            magnetic_field='Cone mode is geometry only. No magnetic-field prescription is available.')
        payload.pop('reference_gcs')
        payload['deformation']['coefficient_unit']='fraction_of_deformation_scale'
        payload['validity']['note']='Injectivity certified on the containing reference box by ||D displacement|| < 1.'
    write_json(folder/'shape.json',payload)
    return folder/'shape.json'


def read_shape(path):
    payload=json.loads(Path(path).read_text())
    if payload.get('format') not in (SHAPE_FORMAT,CONE_SHAPE_FORMAT) or payload.get('geometry_only') is not True:
        raise ValueError('Not a supported geometry-only shape file.')
    d=Deformation.from_dict(payload['deformation'])
    from .deformation import validate_reference, validate_gcs
    parameters = (cone_parameters(dict(payload['reference_cone'], model='cone'))
                  if payload['format']==CONE_SHAPE_FORMAT else payload['reference_gcs'])
    if payload['format'] == SHAPE_FORMAT:
        validate_gcs(parameters)
    else:
        validate_reference(parameters)
    if payload['format']==CONE_SHAPE_FORMAT and (payload.get('model')!='cone' or
            payload.get('reference_geometry_policy')!=CONE_POLICY or
            not np.isclose(payload.get('deformation_scale_rsun',0),reference_scale(parameters),rtol=1e-12)):
        raise ValueError('Inconsistent cone geometry policy or deformation scale.')
    normalize_epoch(payload['epoch_utc'])
    if not np.isclose(payload['solar_radius_cm'],SOLAR_RADIUS_CM,rtol=1e-12,atol=0):
        raise ValueError('Unsupported solar-radius convention; convert physical units explicitly.')
    if not np.allclose(payload['native_to_hgs'],native_to_hgs(parameters),atol=1e-12,rtol=1e-12):
        raise ValueError('Inconsistent coordinate transformation.')
    return payload,d

#!/usr/bin/env python3
"""Independent geometry checks for a recorded deformable bag / teddy trajectory.

Required NPZ arrays (world SI coordinates):
  time[T], bag[T,N,3], bear[T,M,3], stages[T] (Unicode, optional).
Optional: bag_faces[F,3], bear_faces[G,3], bag_rest[N,3], table_z scalar,
  cloth_radius scalar, body_face_indices, rim_indices (ordered).
Default topology comes ONLY from the supplied assets next to this script.
A tetrahedral bear may include interior nodes if bear_faces indexes its exterior.
This verifier does not treat stage names as evidence that a task succeeded.
It does not verify grasp forces, commanded motion, constitutive correctness, or
continuous collision freedom between saved frames. All such limits are reported.

Usage: python verify_trajectory.py results/trajectory.npz --output results/verification.json
       python verify_trajectory.py --self-test
"""
from __future__ import annotations
import argparse
import json
from collections import Counter
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parent

def load_obj(path):
    vertices, faces = [], []
    for line in Path(path).read_text().splitlines():
        p = line.split()
        if not p: continue
        if p[0] == 'v': vertices.append([float(x) for x in p[1:4]])
        if p[0] == 'f':
            ids = [int(x.split('/')[0]) - 1 for x in p[1:]]
            faces.extend([[ids[0], ids[i], ids[i+1]] for i in range(1, len(ids)-1)])
    return np.asarray(vertices), np.asarray(faces, dtype=int)

def cross2(a, b):
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]

def point_in_polygon(p, poly):
    """Even-odd 2D polygon test; points exactly on boundary require distance check."""
    p = np.atleast_2d(p)
    a, b = poly, np.roll(poly, -1, axis=0)
    py, px = p[:, None, 1], p[:, None, 0]
    dy = b[:, 1] - a[:, 1]
    crossing = ((a[:, 1] > py) != (b[:, 1] > py))
    xcut = a[:, 0] + (py - a[:, 1]) * (b[:, 0]-a[:, 0]) / np.where(np.abs(dy)>1e-15,dy,1e-15)
    return np.count_nonzero(crossing & (px < xcut), axis=1) % 2 == 1

def point_polygon_distance(p, poly):
    p = np.atleast_2d(p)
    a, b = poly, np.roll(poly, -1, axis=0)
    edge = b-a
    q = p[:, None, :] - a[None, :, :]
    t = np.einsum('pki,ki->pk', q, edge) / np.maximum(np.sum(edge*edge,axis=1),1e-30)
    closest = a[None,:,:] + np.clip(t,0,1)[...,None]*edge[None,:,:]
    return np.sqrt(np.min(np.sum((p[:,None,:]-closest)**2,axis=2),axis=1))

def polygon_crossings(poly, eps=1e-10):
    a, b = poly, np.roll(poly,-1,axis=0)
    out = []
    for i in range(len(poly)):
        for j in range(i+2,len(poly)):
            if i == 0 and j == len(poly)-1: continue
            d1,d2=cross2(b[i]-a[i],a[j]-a[i]),cross2(b[i]-a[i],b[j]-a[i])
            d3,d4=cross2(b[j]-a[j],a[i]-a[j]),cross2(b[j]-a[j],b[i]-a[j])
            if d1*d2 < -eps*eps and d3*d4 < -eps*eps: out.append([i,j])
    return out

def triangulate_polygon(poly):
    """Ear clipping; fail closed for folded/self-intersecting/degenerate projections."""
    area = np.sum(cross2(poly,np.roll(poly,-1,axis=0)))/2
    if abs(area)<1e-10 or polygon_crossings(poly): return None
    order=list(range(len(poly)))
    if area<0: order.reverse()
    out=[]; budget=len(poly)**2
    while len(order)>3 and budget>0:
        budget-=1; found=False
        for k in range(len(order)):
            ia,ib,ic=order[k-1],order[k],order[(k+1)%len(order)]
            a,b,c=poly[[ia,ib,ic]]
            if cross2(b-a,c-b)<=1e-12: continue
            other=[j for j in order if j not in [ia,ib,ic]]
            pp=poly[other]
            # Strict interior blocks an ear; collinear rim points may be removed later.
            inside=(cross2(b-a,pp-a)>1e-12)&(cross2(c-b,pp-b)>1e-12)&(cross2(a-c,pp-c)>1e-12)
            if np.any(inside): continue
            out.append([ia,ib,ic]);order.pop(k);found=True;break
        if not found:
            # Remove collinear vertices only for triangulation, not mouth metrics.
            for k in range(len(order)):
                a,b,c=poly[[order[k-1],order[k],order[(k+1)%len(order)]]]
                if abs(cross2(b-a,c-b))<1e-10:
                    order.pop(k);found=True;break
            if not found: return None
    if len(order)==3: out.append(order)
    if not out: return None
    triangles=np.asarray(out,dtype=int)
    if area<0: triangles=triangles[:,[0,2,1]]
    return triangles

def mouth_geometry(rim, planarity_limit=.025):
    center=rim.mean(0)
    _,_,vt=np.linalg.svd(rim-center,full_matrices=False)
    basis=vt[:2].T
    area_vector=np.cross(rim,np.roll(rim,-1,axis=0)).sum(0)/2
    normal=np.cross(basis[:,0],basis[:,1])
    if normal@area_vector<0: basis[:,1]*=-1;normal*=-1
    projected=(rim-center)@basis
    deviations=(rim-center)@normal
    crossings=polygon_crossings(projected)
    cap=triangulate_polygon(projected) if not crossings else None
    planar_area=abs(float(np.sum(cross2(projected,np.roll(projected,-1,axis=0)))/2))
    bounds=np.vstack((projected.min(0),projected.max(0)))
    # Grid lower bound, not an exact maximum; every reported radius is achievable in projection.
    radius=0.; best=None
    if cap is not None:
        xx=np.linspace(bounds[0,0],bounds[1,0],35)
        yy=np.linspace(bounds[0,1],bounds[1,1],35)
        grid=np.array(np.meshgrid(xx,yy)).reshape(2,-1).T
        grid=grid[point_in_polygon(grid,projected)]
        if len(grid):
            distance=point_polygon_distance(grid,projected)
            k=int(np.argmax(distance));radius=float(distance[k]);best=grid[k].tolist()
    cap_area=None
    if cap is not None:
        tri=rim[cap]
        cap_area=float(np.linalg.norm(np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]),axis=1).sum()/2)
    nonplanarity=float(np.max(np.abs(deviations)))
    return dict(center=center,basis=basis,normal=normal,projected=projected,cap=cap,
        metrics=dict(projected_area_m2=planar_area,triangulated_cap_area_m2=cap_area,
          area_vector_m2=area_vector.tolist(),best_fit_plane_max_deviation_m=nonplanarity,
          projected_axis_extents_m=np.ptp(projected,axis=0).tolist(),
          inscribed_circle_diameter_lower_bound_m=2*radius,inscribed_circle_center_plane_m=best,
          projected_polygon_crossings=len(crossings),cap_triangulation_valid=cap is not None,
          planar_aperture_reliable=cap is not None and nonplanarity<=planarity_limit))

def winding_inside(points, vertices, faces, batch=24):
    """Generalized winding number for a consistently oriented closed triangle surface."""
    triangles=vertices[faces]; result=[]
    for start in range(0,len(points),batch):
        q=triangles[None,:,:,:]-points[start:start+batch,None,None,:]
        a,b,c=q[:,:,0],q[:,:,1],q[:,:,2]
        la,lb,lc=np.linalg.norm(a,axis=-1),np.linalg.norm(b,axis=-1),np.linalg.norm(c,axis=-1)
        numerator=np.einsum('pfi,pfi->pf',a,np.cross(b,c))
        denominator=la*lb*lc+np.einsum('pfi,pfi->pf',a,b)*lc+np.einsum('pfi,pfi->pf',b,c)*la+np.einsum('pfi,pfi->pf',c,a)*lb
        winding=np.sum(2*np.arctan2(numerator,denominator),axis=1)/(4*np.pi)
        result.extend(winding.tolist())
    w=np.asarray(result)
    return np.abs(w)>.5,w

def triangle_crossings(vertices_a, faces_a, vertices_b, faces_b, self_mesh=False, eps=1e-5):
    """All broad-phase candidate pairs at this saved frame; strict plane-crossing test.
    Coplanar contact is reported as ambiguous, not certified interpenetration.
    Touching within eps is not counted as strict crossing. Faces sharing a material
    vertex are excluded only for self-intersection checks.
    """
    a,b=vertices_a[faces_a],vertices_b[faces_b]
    ca,cb=a.mean(1),b.mean(1)
    ra=np.linalg.norm(a-ca[:,None,:],axis=2).max(1)
    rb=np.linalg.norm(b-cb[:,None,:],axis=2).max(1)
    tree_a,tree_b=cKDTree(ca),cKDTree(cb)
    neighbors=tree_a.query_ball_tree(tree_b,float(ra.max()+rb.max()+eps))
    ia=np.repeat(np.arange(len(a)),[len(x) for x in neighbors])
    ib=np.fromiter((j for row in neighbors for j in row),dtype=int,count=len(ia))
    if self_mesh:
        keep=ib>ia;ia,ib=ia[keep],ib[keep]
        share=np.any(faces_a[ia,:,None]==faces_b[ib,None,:],axis=(1,2))
        ia,ib=ia[~share],ib[~share]
    keep=np.linalg.norm(ca[ia]-cb[ib],axis=1)<=ra[ia]+rb[ib]+eps
    ia,ib=ia[keep],ib[keep]
    amin,amax=a.min(1),a.max(1);bmin,bmax=b.min(1),b.max(1)
    keep=np.all(amax[ia]>=bmin[ib]-eps,axis=1)&np.all(bmax[ib]>=amin[ia]-eps,axis=1)
    ia,ib=ia[keep],ib[keep]
    if len(ia)==0:return dict(strict_crossing_pairs=0,coplanar_ambiguous_pairs=0,broad_phase_pairs=0,example_face_pairs=[])
    aa,bb=a[ia],b[ib]
    def edge_hits(source,target):
        normal=np.cross(target[:,1]-target[:,0],target[:,2]-target[:,0])
        nl=np.linalg.norm(normal,axis=1);normal=normal/np.maximum(nl[:,None],1e-30)
        distances=np.einsum('pki,pi->pk',source-target[:,None,0],normal)
        e0,e1=target[:,1]-target[:,0],target[:,2]-target[:,0]
        d00=np.einsum('pi,pi->p',e0,e0);d01=np.einsum('pi,pi->p',e0,e1);d11=np.einsum('pi,pi->p',e1,e1)
        denominator=d00*d11-d01*d01
        hit=np.zeros(len(source),dtype=bool)
        for k in range(3):
            j=(k+1)%3;ds,de=distances[:,k],distances[:,j]
            crosses=((ds>eps)&(de<-eps))|((ds<-eps)&(de>eps))
            t=ds/np.where(abs(ds-de)>1e-30,ds-de,1e-30)
            point=source[:,k]+t[:,None]*(source[:,j]-source[:,k])-target[:,0]
            d20=np.einsum('pi,pi->p',point,e0);d21=np.einsum('pi,pi->p',point,e1)
            v=(d11*d20-d01*d21)/np.maximum(denominator,1e-30)
            w=(d00*d21-d01*d20)/np.maximum(denominator,1e-30)
            hit|=crosses&(v>=-1e-7)&(w>=-1e-7)&(v+w<=1+1e-7)
        return hit,np.max(abs(distances),axis=1)<=eps
    h1,c1=edge_hits(aa,bb);h2,c2=edge_hits(bb,aa)
    hit=h1|h2; idx=np.flatnonzero(hit)
    return dict(strict_crossing_pairs=int(hit.sum()),coplanar_ambiguous_pairs=int((c1&c2).sum()),broad_phase_pairs=len(ia),example_face_pairs=np.column_stack((ia[idx[:20]],ib[idx[:20]])).tolist())

def plane_cross_section(vertices, faces, mouth):
    triangles=vertices[faces]
    distances=(triangles-mouth['center'])@mouth['normal']
    points=[]
    for k in range(3):
        j=(k+1)%3;d0,d1=distances[:,k],distances[:,j]
        selected=((d0>1e-8)&(d1<-1e-8))|((d0<-1e-8)&(d1>1e-8))
        alpha=d0[selected]/(d0[selected]-d1[selected])
        points.append(triangles[selected,k]+alpha[:,None]*(triangles[selected,j]-triangles[selected,k]))
    points=np.concatenate(points)
    if len(points)==0:return dict(plane_intersection_points=0,intersection_inside_aperture_fraction=None,minimum_projected_edge_clearance_m=None)
    projected=(points-mouth['center'])@mouth['basis']
    inside=point_in_polygon(projected,mouth['projected'])
    distance=point_polygon_distance(projected,mouth['projected'])
    signed=np.where(inside,distance,-distance)
    return dict(plane_intersection_points=len(points),intersection_inside_aperture_fraction=float(inside.mean()),minimum_projected_edge_clearance_m=float(signed.min()),note='Cross-section of teddy with infinite best-fit mouth plane; an outside intersection is not alone a wall penetration.')

def jsonable(value):
    if isinstance(value,dict):return {k:jsonable(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)):return [jsonable(v) for v in value]
    if isinstance(value,np.ndarray):return jsonable(value.tolist())
    if isinstance(value,(np.integer,np.floating,np.bool_)):return jsonable(value.item())
    if isinstance(value,float) and not np.isfinite(value):return None
    return value

def verify(path, assets, max_frames=32, table_z_override=None, penetration_tolerance=.001,
           stretch_limit=1.15, planarity_limit=.025):
    data=np.load(path,allow_pickle=False)
    time=np.asarray(data['time'],dtype=float)
    bag=np.asarray(data['bag'],dtype=float);bear=np.asarray(data['bear'],dtype=float)
    if bag.ndim!=3 or bear.ndim!=3 or bag.shape[2]!=3 or bear.shape[2]!=3 or len(time)!=len(bag) or len(time)!=len(bear):
        raise ValueError('Expected time[T], bag[T,N,3], bear[T,M,3] with matching T.')
    if len(time)<2:raise ValueError('At least two recorded frames are required.')
    stages=np.asarray(data['stages']).astype(str) if 'stages' in data else np.full(len(time),'unlabeled')
    if len(stages)!=len(time):raise ValueError('stages must have T entries.')
    asset=np.load(assets/'flat_two_panel_bag_offset40_coarse.npz')
    bf=np.asarray(data['bag_faces'] if 'bag_faces' in data else asset['faces'],dtype=int)
    rest=np.asarray(data['bag_rest'] if 'bag_rest' in data else asset['points'],dtype=float)
    body_idx=np.asarray(data['body_face_indices'] if 'body_face_indices' in data else asset['body_face_indices'],dtype=int)
    body_faces=bf[body_idx]
    if 'rim_indices' in data:rim=np.asarray(data['rim_indices'],dtype=int)
    else:
        front,back=asset['panel_front_grid'][-1],asset['panel_back_grid'][-1]
        rim=np.concatenate((front,back[-2:0:-1]))
    if 'bear_faces' in data:tf=np.asarray(data['bear_faces'],dtype=int)
    else:
        tv,tf=load_obj(assets/'bear_uniform_coarse_s663.obj')
        if bear.shape[1]!=len(tv):raise ValueError('Bear vertex count differs from supplied OBJ; provide bear_faces or original surface reconstruction.')
    if rest.shape!=bag.shape[1:]:raise ValueError('bag_rest must match bag vertex shape.')
    if bf.max()>=bag.shape[1] or tf.max()>=bear.shape[1]:raise ValueError('Face index exceeds vertex count.')
    # Orient rim boundary opposite body boundary to close cavity consistently.
    a,b=int(rim[0]),int(rim[1]);body_edge=None
    for tri in body_faces:
        for k in range(3):
            edge=(int(tri[k]),int(tri[(k+1)%3]))
            if set(edge)=={a,b}:body_edge=edge
    if body_edge==(a,b):rim=rim[::-1]
    table_z=float(table_z_override if table_z_override is not None else data['table_z'] if 'table_z' in data else .74)
    radius=float(data['cloth_radius'] if 'cloth_radius' in data else .0003)
    report=dict(input=str(Path(path).resolve()),schema_version=1,frames=len(time),duration_s=float(time[-1]-time[0]),
        stage_labels_are_descriptive_only=True,thresholds=dict(table_z_m=table_z,table_penetration_tolerance_m=penetration_tolerance,cloth_radius_m=radius,maximum_screening_edge_stretch=stretch_limit,maximum_aperture_plane_deviation_m=planarity_limit),
        limitations=['Geometry-only checks cannot verify frictional grasp retention, force/torque limits, robot collisions, or realistic constitutive parameters.',
          'Saved-frame sampling cannot prove continuous collision freedom between frames.',
          'A nonplanar mouth has no unique planar aperture. Projected aperture and temporary cap are explicitly approximations.',
          'A body-surface containment test assumes original bag topology remains valid; deformation self-intersections invalidate that interpretation.',
          'Coplanar or near-touching triangle pairs are ambiguous contact cases; the strict-crossing test excludes contacts within its numerical tolerance.'])
    finite=bool(np.isfinite(time).all() and np.isfinite(bag).all() and np.isfinite(bear).all())
    monotonic=bool(np.all(np.diff(time)>0))
    report['basic_checks']=dict(all_values_finite=finite,time_strictly_increasing=monotonic,max_saved_timestep_s=float(np.max(np.diff(time))))
    if not finite:
        report.update(geometry_checks_passed=False,full_task_verified=False,unresolved_flags=['Nonfinite trajectory values; further geometry checks skipped.'])
        return report
    edges=np.unique(np.sort(np.concatenate((bf[:,[0,1]],bf[:,[1,2]],bf[:,[2,0]])),axis=1),axis=0)
    rest_lengths=np.linalg.norm(rest[edges[:,1]]-rest[edges[:,0]],axis=1)
    if np.any(rest_lengths<1e-10):raise ValueError('Zero-length rest edges prevent meaningful cloth strain checks.')
    surface_ids=np.unique(tf)
    edge_stats=[];mouths=[];per_frame=[]
    for i in range(len(time)):
        ratios=np.linalg.norm(bag[i,edges[:,1]]-bag[i,edges[:,0]],axis=1)/rest_lengths
        edge_stats.append(dict(maximum=float(ratios.max()),p99=float(np.quantile(ratios,.99)),minimum=float(ratios.min()),fraction_above_limit=float(np.mean(ratios>stretch_limit))))
        mo=mouth_geometry(bag[i,rim],planarity_limit);mouths.append(mo)
        bt=bag[i,bf];ta=bear[i,tf]
        bear_volume=float(np.einsum('ij,ij->i',ta[:,0],np.cross(ta[:,1],ta[:,2])).sum()/6)
        bag_pen=max(0.,table_z+radius-float(bag[i,:,2].min()))
        bear_pen=max(0.,table_z-float(bear[i,surface_ids,2].min()))
        min_area=float(np.linalg.norm(np.cross(bt[:,1]-bt[:,0],bt[:,2]-bt[:,0]),axis=1).min()/2)
        per_frame.append(dict(frame=i,time_s=float(time[i]),stage=stages[i],mouth=mo['metrics'],bear_cross_section_at_mouth=plane_cross_section(bear[i],tf,mo),cloth_edge_stretch=edge_stats[-1],bag_table_penetration_m=bag_pen,bear_table_penetration_m=bear_pen,bear_signed_volume_m3=bear_volume,minimum_bag_triangle_area_m2=min_area))
    # Entry detection uses actual tracked material vertices, not centroid proximity.
    crossings=[]
    for i in range(1,len(time)):
        m0,m1=mouths[i-1],mouths[i]
        if not (m0['metrics']['planar_aperture_reliable'] and m1['metrics']['planar_aperture_reliable']):continue
        p0,p1=bear[i-1,surface_ids],bear[i,surface_ids]
        d0=(p0-m0['center'])@m0['normal'];d1=(p1-m1['center'])@m1['normal']
        inward=np.flatnonzero((d0>1e-5)&(d1<-1e-5))
        outward=np.flatnonzero((d0<-1e-5)&(d1>1e-5))
        for direction,ids in [('inward',inward),('outward',outward)]:
            count=0;clearances=[]
            for k in ids:
                alpha=float(d0[k]/(d0[k]-d1[k]));p=(1-alpha)*p0[k]+alpha*p1[k]
                rr=(1-alpha)*bag[i-1,rim]+alpha*bag[i,rim]
                center=rr.mean(0);basis=(1-alpha)*m0['basis']+alpha*m1['basis']
                # Re-orthogonalize the interpolated 2D frame.
                q,_=np.linalg.qr(basis);poly=(rr-center)@q;point=(p-center)@q
                if point_in_polygon(point,poly)[0]:
                    count+=1;clearances.append(float(point_polygon_distance(point,poly)[0]))
            if count:crossings.append(dict(frame_before=i-1,frame_after=i,direction=direction,vertex_crossing_count=count,max_projected_edge_clearance_m=max(clearances),method='interpolated material-vertex crossing of deformed mouth projection'))
    # Broad sampling plus every stage transition and the final frame.
    sampled=set(np.linspace(0,len(time)-1,min(max_frames,len(time))).astype(int).tolist())
    transition=np.flatnonzero(stages[1:]!=stages[:-1])+1
    sampled.update(transition.tolist());sampled.update((transition-1).tolist());sampled.add(len(time)-1)
    tail_start=max(0,int(np.searchsorted(time,time[-1]-.5,side='right'))-1)
    sampled.update(np.linspace(tail_start,len(time)-1,min(6,len(time)-tail_start)).astype(int).tolist())
    collision_frames=[];containment_frames=[]
    for i in sorted(sampled):
        mo=mouths[i]
        collisions=triangle_crossings(bag[i],bf,bear[i],tf)
        self_intersections=triangle_crossings(bag[i],bf,bag[i],bf,self_mesh=True)
        collision_frames.append(dict(frame=i,time_s=float(time[i]),stage=stages[i],bear_bag=collisions,bag_self=self_intersections))
        if mo['cap'] is None:
            containment_frames.append(dict(frame=i,time_s=float(time[i]),valid=False,reason='Mouth projection cannot be capped without a crossing or degeneracy.'));continue
        cap_faces=rim[mo['cap']]
        cavity_faces=np.concatenate((body_faces,cap_faces))
        final=i==len(time)-1
        ids=surface_ids if final else surface_ids[np.linspace(0,len(surface_ids)-1,min(96,len(surface_ids))).astype(int)]
        points=bear[i,ids]
        if final:points=np.concatenate((points,bear[i,tf].mean(1)))
        inside,w=winding_inside(points,bag[i],cavity_faces)
        valid=bool(mo['metrics']['planar_aperture_reliable'] and self_intersections['strict_crossing_pairs']==0)
        containment_frames.append(dict(frame=i,time_s=float(time[i]),valid=valid,all_original_surface_vertices_checked=final,all_bear_triangle_centroids_checked=final,points_checked=len(points),inside_fraction=float(inside.mean()),outside_points=int((~inside).sum()),minimum_abs_winding=float(abs(w).min()),maximum_abs_winding=float(abs(w).max()),reason=None if valid else 'Nonplanar aperture or bag self-crossing limits cavity interpretation.'))
    final_containment=containment_frames[-1]
    max_bag_pen=max(f['bag_table_penetration_m'] for f in per_frame)
    max_bear_pen=max(f['bear_table_penetration_m'] for f in per_frame)
    max_stretch=max(x['maximum'] for x in edge_stats)
    intersections=sum(x['bear_bag']['strict_crossing_pairs'] for x in collision_frames)
    self_intersections=sum(x['bag_self']['strict_crossing_pairs'] for x in collision_frames)
    inward=sum(x['vertex_crossing_count'] for x in crossings if x['direction']=='inward')
    final_inside=bool(final_containment.get('valid') and final_containment.get('inside_fraction',0)>=.995)
    summary=dict(initial_projected_mouth_area_m2=per_frame[0]['mouth']['projected_area_m2'],maximum_projected_mouth_area_m2=max(f['mouth']['projected_area_m2'] for f in per_frame),maximum_inscribed_circle_diameter_lower_bound_m=max(f['mouth']['inscribed_circle_diameter_lower_bound_m'] for f in per_frame),maximum_cloth_edge_stretch=max_stretch,maximum_bag_table_penetration_m=max_bag_pen,maximum_bear_table_penetration_m=max_bear_pen,sampled_bear_bag_strict_crossing_pairs=intersections,sampled_bag_self_crossing_pairs=self_intersections,inward_mouth_vertex_crossing_candidates=inward,final_bear_surface_contained=final_inside,final_containment=final_containment,sampled_collision_frames=len(collision_frames),unexamined_collision_frames=len(time)-len(collision_frames))
    flags=[]
    if not monotonic:flags.append('Recorded timestamps are not strictly increasing.')
    if max_bag_pen>penetration_tolerance or max_bear_pen>penetration_tolerance:flags.append('Recorded mesh passes below the tabletop tolerance.')
    if max_stretch>stretch_limit:flags.append('Cloth edge stretch exceeds the configured screening threshold; inspect constitutive parameters and integration.')
    if intersections:flags.append('Strict teddy/bag surface crossings were detected at sampled frames.')
    if self_intersections:flags.append('Strict bag self-crossings were detected at sampled frames.')
    if not inward:flags.append('No reliable inward mouth passage was observed between saved frames; entry is unverified.')
    if not final_inside:flags.append('Final teddy containment inside the measured bag cavity was not verified.')
    if min(f['minimum_bag_triangle_area_m2'] for f in per_frame)<1e-12:flags.append('At least one cloth triangle becomes degenerate; topology/cavity checks require caution.')
    if np.any([f['bear_signed_volume_m3']<=0 for f in per_frame]):flags.append('Nonpositive signed teddy surface volume; surface winding or severe deformation needs inspection.')
    near_final=[x for x in containment_frames if x['frame']>=tail_start]
    covered_interval=float(near_final[-1]['time_s']-near_final[0]['time_s']) if near_final else 0.
    sustained=bool(len(near_final)>=2 and covered_interval>=.5-1e-8 and all(x.get('valid') and x.get('inside_fraction',0)>=.98 for x in near_final))
    summary['final_containment_sampled_interval_s']=covered_interval
    summary['contained_for_last_half_second_at_sampled_frames']=sustained
    if not sustained:flags.append('Sustained final containment for 0.5 s is unverified; record a longer settling interval if needed.')
    report.update(summary=summary,per_frame=per_frame,mouth_crossing_candidates=crossings,containment_samples=containment_frames,triangle_intersection_samples=collision_frames,geometry_checks_passed=not flags,full_task_verified=False,unresolved_flags=flags+['Initial handle grasp, teddy grasp/release, final second-handle grasp, contact forces, robot collision freedom, and physical material identification require separate evidence.'])
    return report

def self_test():
    square=np.array([[-1.,-1.],[1.,-1.],[1.,1.],[-1.,1.]])
    assert point_in_polygon([[0,0],[2,0]],square).tolist()==[True,False]
    assert abs(point_polygon_distance([[0,0]],square)[0]-1)<1e-12
    assert len(triangulate_polygon(square))==2
    assert triangulate_polygon(square[[0,2,1,3]]) is None
    cube=np.array([[-1,-1,-1],[1,-1,-1],[1,1,-1],[-1,1,-1],[-1,-1,1],[1,-1,1],[1,1,1],[-1,1,1]],dtype=float)
    cf=np.array([[0,2,1],[0,3,2],[4,5,6],[4,6,7],[0,1,5],[0,5,4],[1,2,6],[1,6,5],[2,3,7],[2,7,6],[3,0,4],[3,4,7]])
    inside,w=winding_inside(np.array([[0,0,0],[3,0,0]]),cube,cf)
    assert inside.tolist()==[True,False],w
    a=np.array([[-1,-1,0],[1,-1,0],[0,1,0]],float);b=np.array([[0,0,-1],[0,0,1],[.5,0,1]],float);f=np.array([[0,1,2]])
    assert triangle_crossings(a,f,b,f)['strict_crossing_pairs']==1
    assert triangle_crossings(a,f,b+[5,0,0],f)['strict_crossing_pairs']==0
    mo=mouth_geometry(np.column_stack((square,np.zeros(4))))
    assert abs(mo['metrics']['projected_area_m2']-4)<1e-10
    assert mo['metrics']['planar_aperture_reliable']
    print('Self-test passed: polygon inclusion/capping, winding containment, separated and crossing triangles, aperture area.')

def main():
    parser=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('trajectory',nargs='?',type=Path)
    parser.add_argument('--assets',type=Path,default=ROOT/'assets')
    parser.add_argument('--output',type=Path)
    parser.add_argument('--max-sampled-frames',type=int,default=32)
    parser.add_argument('--table-z',type=float)
    parser.add_argument('--penetration-tolerance',type=float,default=.001)
    parser.add_argument('--stretch-limit',type=float,default=1.15)
    parser.add_argument('--planarity-limit',type=float,default=.025)
    parser.add_argument('--self-test',action='store_true')
    args=parser.parse_args()
    if args.self_test:self_test();return
    if args.trajectory is None:parser.error('trajectory is required unless --self-test is used')
    report=verify(args.trajectory,args.assets,args.max_sampled_frames,args.table_z,args.penetration_tolerance,args.stretch_limit,args.planarity_limit)
    output=args.output or args.trajectory.with_name('verification.json')
    output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(jsonable(report),indent=2,allow_nan=False))
    print(json.dumps(jsonable(dict(output=str(output.resolve()),geometry_checks_passed=report['geometry_checks_passed'],full_task_verified=report['full_task_verified'],summary=report.get('summary'),unresolved_flags=report['unresolved_flags'])),indent=2))

if __name__=='__main__':main()

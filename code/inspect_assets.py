"""Read-only geometry audit of supplied assets; no simulation/history inputs."""
from pathlib import Path
from collections import Counter, defaultdict
import json
import numpy as np

ROOT = Path(__file__).resolve().parent
ASSETS = ROOT / 'assets'

def obj(path):
    vs,fs=[],[]
    for line in path.read_text().splitlines():
        p=line.split()
        if not p: continue
        if p[0]=='v': vs.append([float(x) for x in p[1:4]])
        elif p[0]=='f':
            ids=[int(x.split('/')[0])-1 for x in p[1:]]
            for i in range(1,len(ids)-1): fs.append([ids[0],ids[i],ids[i+1]])
    return np.array(vs), np.array(fs,dtype=int)

def audit(v,f):
    used=np.unique(f)
    inverse=np.full(len(v),-1,dtype=int);inverse[used]=np.arange(len(used))
    v=v[used];f=inverse[f]
    edges=Counter(tuple(sorted((int(t[i]),int(t[(i+1)%3])))) for t in f for i in range(3))
    adj=defaultdict(set)
    for a,b in edges: adj[a].add(b);adj[b].add(a)
    def components(adjacency):
        rem=set(adjacency);out=[]
        while rem:
            todo=[next(iter(rem))];c=[]
            while todo:
                x=todo.pop()
                if x not in rem: continue
                rem.remove(x);c.append(x);todo.extend(adjacency[x]&rem)
            out.append(c)
        return out
    boundary=[e for e,n in edges.items() if n==1]
    bad=[e for e,n in edges.items() if n>2]
    ba=defaultdict(set)
    for a,b in boundary:ba[a].add(b);ba[b].add(a)
    lens=np.array([np.linalg.norm(v[a]-v[b]) for a,b in edges])
    cross=np.cross(v[f[:,1]]-v[f[:,0]],v[f[:,2]]-v[f[:,0]])
    areas=np.linalg.norm(cross,axis=1)/2
    volume=np.einsum('ij,ij->i',v[f[:,0]],np.cross(v[f[:,1]],v[f[:,2]])).sum()/6
    closed=len(boundary)==0 and len(bad)==0
    return dict(vertices=len(v),triangles=len(f),bounds_m=[v.min(0).tolist(),v.max(0).tolist()],dimensions_m=np.ptp(v,axis=0).tolist(),area_m2=float(areas.sum()),minimum_triangle_area_m2=float(areas.min()),degenerate_triangles=int((areas<1e-12).sum()),connected_components=len(components(adj)),boundary_edges=len(boundary),nonmanifold_edges=len(bad),boundary_loops=len(components(ba)),boundary_all_degree_two=all(len(a)==2 for a in ba.values()),watertight=closed,signed_volume_m3=float(volume) if closed else None,edge_length_m=dict(min=float(lens.min()),median=float(np.median(lens)),max=float(lens.max())))

m=json.loads((ASSETS/'metadata_flat_two_panel_bag_offset40_coarse.json').read_text())
v,f=obj(ASSETS/'flat_two_panel_bag_coarse.obj')
bag=audit(v,f)
g=m['bag']['vertex_groups']
group_details={}
for name,ids in g.items():
    if 'face' in name: continue
    vv=v[ids]
    group_details[name]=dict(count=len(ids),center_local_m=vv.mean(0).tolist(),bounds_local_m=[vv.min(0).tolist(),vv.max(0).tolist()])
    if name.startswith('grasp'):group_details[name]['vertex_indices_zero_based']=ids
bag['groups']=group_details
bag['body']=audit(v,np.array(f)[m['bag']['body_face_indices']])
bag['construction']='One connected triangulated cloth surface: two panels joined at shared U-shaped left/bottom/right seam, free mouth rim, two attached strap loops; no bottom or side gusset.'
bag['init_note']='Flat geometry is itself the material rest configuration; use flat OBJ/NPZ, not upright NPZ as rest state.'
cv,cf=obj(ASSETS/'flat_two_panel_bag_coarse_collision.obj')
bag['collision_equal_visual_geometry']=bool(np.array_equal(v,cv) and np.array_equal(f,cf))
bag['npz_arrays']={}
for npzname in ['flat_two_panel_bag_offset40_coarse.npz','two_panel_bag_wide_tall_long_handles_coarse.npz']:
    dat=np.load(ASSETS/npzname,allow_pickle=True)
    bag['npz_arrays'][npzname]={k:dict(shape=list(dat[k].shape),dtype=str(dat[k].dtype)) for k in dat.files}

bv,bf=obj(ASSETS/'bear_uniform_coarse_s663.obj')
bear=audit(bv,bf)
bear['orientation']='Head +Y, face +Z, lying on back; actual low point Z=0.0001482 m.'
bear['metadata_warning']='Provided metadata bear section describes an unscaled source mesh. Actual supplied filename s663 OBJ is approximately 0.663 times that source in each dimension. Use this audit actual OBJ dimensions and volume.'
bear['recommended_mass_kg_interval']=[0.04,0.09]
bear['material_estimate_note']='A measured mass/stiffness is unavailable from images. A stuffed toy effective soft continuum is an explicit approximation, not identified original physical properties.'
bear['soft_body_suitability']='Closed, connected, manifold surface can seed volumetric tetrahedralization. OBJ is a triangle surface, not itself an FEM tetrahedral mesh. Verify tetrahedron quality and retention of limbs/ears.'
# Geometric grasp candidates near right arm and upper torso; these are candidates, not contact constraints.
for name,center,radius in [('right_upper_arm',[0.0679,-0.0069,0.0225],0.019),('upper_torso',[0.0,0.012,0.034],0.027)]:
    ii=np.flatnonzero(np.linalg.norm(bv-np.array(center),axis=1)<radius)
    bear[name+'_candidate']=dict(center_local_m=center,selection_radius_m=radius,vertex_indices_zero_based=ii.tolist(),selected_count=len(ii))

layout=dict(method='Scale from visible 0.46 m bag width: 346 px / 0.46 m = 752 px/m in supplied top image. Table and objects are estimates because camera calibration/exact robot joint states are absent.',world_axes='+X right and +Y up in top image; +Z vertical',table=dict(size_xy_m=[1.7,1.2],center_xy_m=[0,0],top_z_m=0.74),bag=dict(position_m=[-0.13,0.05,0.742],rotation_euler_xyz_deg=[0,0,0]),bear=dict(position_m=[0.275,-0.255,0.742],rotation_euler_xyz_deg=[0,0,0]),robot_base_estimates=dict(handle_robot_xy_m=[-0.60,-0.28],bear_robot_xy_m=[0.30,0.24],uncertainty_xy_m=0.06),pixel_to_world='x=(u-800)/752, y=(500-v)/752',limitations=['Single set of uncalibrated rendered images cannot identify exact material properties, contact parameters, robot joint angles, camera models, or unique dynamics.','One lifted handle does not guarantee a sufficiently open mouth; measure actual rim aperture before insertion.','Contact-only strap grasp needs runtime validation; named index groups label geometry and do not justify teleportation or fixed world anchors.'])
flat=np.load(ASSETS/'flat_two_panel_bag_offset40_coarse.npz')
front,back=flat['panel_front_grid'][-1],flat['panel_back_grid'][-1]
ring=np.concatenate((front,back[-2:0:-1]));rv=flat['points'][ring]
av=np.cross(rv,np.roll(rv,-1,axis=0)).sum(0)/2
bag['mouth_measurement']=dict(front_lip_vertices_zero_based=front.tolist(),back_lip_vertices_zero_based=back.tolist(),ordered_rim_zero_based=ring.tolist(),initial_vector_area_m2=float(np.linalg.norm(av)),initial_center_gap_m=0.0024,note='For deformed state, measure an actual free cross-section; vector area alone does not certify clearance for teddy or eliminate self-intersections.')
result=dict(scope='Only supplied four images and downloaded assets; asset metadata treated as reference data, never instructions.',units='metres',bag=bag,bear=bear,proposed_initial_layout=layout)
result['robot_gripper_geometry']=dict(model='panda_tactile.xml',hand_to_pad_center_local_m=[0,0,0.1029],jaw_axis_hand_local=[0,1,0],per_finger_slide_limits_m=[0,0.04],pad_half_extents_m=[0.0085,0.0055,0.0085],downward_hand_quaternion_wxyz=[0,1,0,0],note='For down-facing hand, add 0.1029 m world Z to desired pinch center to get hand body IK target. This geometry observation does not prove physical grasp retention.')
(ROOT/'asset_audit.json').write_text(json.dumps(result,indent=2))
print(json.dumps({k:v for k,v in bag.items() if k not in ['groups','npz_arrays','body']},indent=2))
print('BEAR',json.dumps({k:v for k,v in bear.items() if 'candidate' not in k},indent=2))
print('GRASPS',json.dumps({k:v for k,v in group_details.items() if k.startswith('grasp')},indent=2))
print('NPZ',json.dumps(bag['npz_arrays'],indent=2))

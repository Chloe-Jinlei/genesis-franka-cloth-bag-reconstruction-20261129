"""CPU entry alternatives for a saved measured state; never edits simulation state."""
from pathlib import Path
import argparse,json
import numpy as np
from manipulation_geometry import choose_observed_entry, current_mouth_frame, model_data
from verify_trajectory import winding_inside,jsonable,triangle_crossings


def evaluate(path,frame=-1,offsets=None):
    with np.load(path,allow_pickle=False) as f:d={k:f[k] for k in f.files}
    i=frame%len(d['time']);bag=d['bag'][i];bear=d['bear'][i];hand=d['hand_pose'][i,1]
    offsets=offsets or [(0,-.04),(0,-.02),(0,0),(0,.02),(0,.04),(0,.06),(.02,0),(-.02,0),(.02,.02),(-.02,.02)]
    inputs=(bag,d['bear_initial'],d['bear_nodes'][i],hand[:3],hand[3:],np.array([.275,-.255,.774]))
    kwargs=dict(current_bear_surface=bear,bear_faces=d['bear_faces'],finger_q=float(d['qpos'][i,1,7:9].mean()))
    report={'source':str(Path(path).resolve()),'frame':i,'time_s':float(d['time'][i]),'full_task_verified':False,
        'scope':'Frozen observed geometry; candidates require continuous robot IK/collision checks, real reorientation, fresh measurement, dynamic contact and post-release containment validation.',
        'containment_threshold_note':'The underlying helper names a >=99.5% vertex fraction predicted_surface_fully_contained. That is a tolerance test, not proof that every surface point is inside. Use best_release_full_surface_check.all_points_inside for the stricter sampled-surface test.',
        'candidate_summaries':[],'best_plan':None}
    eligible=[]
    for offset in offsets:
        choices=choose_observed_entry(*inputs,**kwargs,entry_plane_offset=offset)
        plan=choices['selected_plan']
        for summary in choices['alternatives']:
            report['candidate_summaries'].append({'entry_plane_offset_m':list(offset),**summary})
        if plan is not None:
            eligible.append((plan['predicted_release_containment']['predicted_surface_containment_fraction'],
                             -plan['predicted_release_containment']['rotation_from_observed_pose_deg'],offset,plan))
        print('offset',offset,[(s['orientation'],s['geometric_candidate_available'],s['predicted_surface_containment_fraction'],s['last_clear_sample_depth_m']) for s in choices['alternatives']],flush=True)
    eligible.sort(key=lambda x:x[:2],reverse=True)
    if eligible:
        _,_,offset,plan=eligible[0];report['best_plan']=plan;report['best_entry_plane_offset_m']=list(offset)
        m,_=current_mouth_frame(bag);a=model_data()[0]
        rim=np.r_[a['panel_front_grid'][-1],a['panel_back_grid'][-1][-2:0:-1]]
        bodyfaces=a['faces'][a['body_face_indices']]
        # Orient the temporary cap opposite the body's shared boundary edge.
        u,v=int(rim[0]),int(rim[1]);edge=None
        for tri in bodyfaces:
            for k in range(3):
                e=(int(tri[k]),int(tri[(k+1)%3]))
                if set(e)=={u,v}:edge=e
        if edge==(u,v):rim=rim[::-1]
        # Recompute cap after possible boundary reversal to preserve indexing.
        from verify_trajectory import mouth_geometry
        mo=mouth_geometry(bag[rim])
        if mo['cap'] is not None:
            faces=np.concatenate((bodyfaces,rim[mo['cap']]))
            vv=(bear-plan['fitted_current_body_reference_world'])@plan['observed_to_desired_rotation'].T+plan['path'][-1]['body_reference_world']
            points=np.concatenate((vv,vv[d['bear_faces']].mean(1)))
            inside,w=winding_inside(points,bag,faces)
            report['best_release_full_surface_check']={'points':len(points),'all_surface_vertices_and_triangle_centroids':True,
                'inside_fraction':float(inside.mean()),'all_points_inside':bool(inside.all()),
                'outside_points':int((~inside).sum()),'minimum_absolute_winding':float(abs(w).min()),
                'maximum_outward_mouth_distance_m':float(((vv-mo['center'])@mo['normal']).max()),
                'temporary_mouth_cap_strict_crossings':triangle_crossings(bag,rim[mo['cap']],vv,d['bear_faces']),
                'body_surface_strict_crossings':triangle_crossings(bag,bodyfaces,vv,d['bear_faces']),
                'bag_self_strict_crossings':triangle_crossings(bag,d['bag_faces'],bag,d['bag_faces'],self_mesh=True),
                'mouth_geometry':mo['metrics']}
    report['mouth']=current_mouth_frame(bag)[1]
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('trajectory',type=Path);p.add_argument('--frame',type=int,default=-1);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();report=evaluate(a.trajectory,a.frame);a.output.write_text(json.dumps(jsonable(report),indent=2)+'\n')


if __name__=='__main__':main()

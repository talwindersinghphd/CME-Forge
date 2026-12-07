"""Two-tier annotation editor, using a separate manual baseline per view/tier."""
import json
import copy
from pathlib import Path
import numpy as np
from scipy.optimize import minimize_scalar
from .distance_metric import PHYSICAL_UNIT, ProjectedDistance
from PyQt5 import QtCore, QtWidgets

from .uncertainty_gui import (UncertaintyPanel, SearchWorker, validate_candidate_design,
    project_boundaries, display_boundaries, PARAMETERS, STRAIGHT, FRONT, CIRCLE, DEFAULT_HISTORY,
    DEFAULT_MAX_PROPOSALS, completion_status, MANUAL_OUTLINE_STYLE)
from .tiered_outlines import (TIERS, COLORS, prepare_checks, check_error, move_segment,
    allowed_rms, allowance_mode, PERCENT_ALLOWANCE, ABSOLUTE_ALLOWANCE, DEFAULT_ALLOWANCES)
from .utils.widgets import CompactDoubleSpinBox
from .utils.info_label import InfoLabel
from .outline_spline import (OutlineSpline, SPLINE_POLICY, LINEAR_POLICY, curve_inputs, clean_points)
from .outline_uncertainty import GCS_GEOMETRY_POLICY
from .shape_models import is_cone, model_kind, CONE_POLICY


class TieredPanel(UncertaintyPanel):
    def __init__(self, gui, layout):
        self.annotation_migration = None
        self.tier_outlines = {}
        self.selected_arcs = {}
        self.outline_curve_policy = LINEAR_POLICY
        self.outline_splines = {}
        self.outline_source_points = None
        self._edit_history = []
        self._drag = None
        self._selected_point = None
        super().__init__(gui, layout)
        self.tier = QtWidgets.QComboBox()
        self.tier.addItem('Tier 1 — clear boundary (cyan)', '1')
        self.tier.addItem('Tier 2 — less certain (yellow)', '2')
        self.tier.setItemText(0, 'Clear (cyan)')
        self.tier.setItemText(1, 'Uncertain (yellow)')
        self.arc = QtWidgets.QComboBox()
        position = self._form.indexOf(self.view) + 1
        self._form.insertWidget(position, self.tier)
        self._form.insertWidget(position + 1, self.arc)
        row = QtWidgets.QHBoxLayout()
        new = QtWidgets.QPushButton('New arc')
        delete = QtWidgets.QPushButton('Delete arc')
        new.clicked.connect(self.new_arc)
        delete.clicked.connect(self.delete_arc)
        self.undo_button.setText('Undo edit')
        self.undo_button.setToolTip('Undo one completed point insertion, drag, deletion or tier change. '
                                    'Before any edit, remove the last point of the selected arc.')
        for button in (new, self.undo_button, delete):
            row.addWidget(button)
        self._form.insertLayout(position + 2, row)
        self.undo_button.show()
        self.assign = QtWidgets.QPushButton('Assign segments to selected tier')
        self.assign.setCheckable(True)
        self.assign.setToolTip('Choose the target tier, enable this mode, then click the line between two outline points '
                               'in the other tier. Right-click to finish. Pan/zoom switches off automatically.')
        self._form.insertWidget(position + 3, self.assign)
        self.assign.toggled.connect(self.toggle_assign)
        self.outline_help = QtWidgets.QLabel(
            '<b>Edit spline:</b> Click the curve to add a point, then drag it onto the CME edge. '
            'Drag an existing point to move it. Click empty image space to extend the selected arc. '
            'The smooth curve shown is the curve used for fitting.<br><br>'
            '<b>Arcs and tiers:</b> Use New arc across gaps. Cyan marks clear boundaries; yellow marks '
            'less certain sections. Click a curve to select its arc. Assignment changes the tier of one '
            'curved segment while retaining its geometry.<br><br>'
            '<b>Editing:</b> Undo edit reverses a whole drag or insertion. Delete/Backspace removes the '
            'selected point; Escape cancels the current drag. Right-click or Stop editing finishes. '
            'Your pan/zoom level is kept; pan/zoom switches editing off.<br><br>'
            'Older straight-line outlines retain their original scoring until Edit spline is enabled. '
            'Enabling it converts the drawn arcs to smooth targets and invalidates older fit scores.')
        self.outline_help.setWordWrap(True)
        self.outline_help.setContentsMargins(0, 8, 0, 0)
        self._form.insertWidget(self._form.indexOf(self.status) + 1, self.outline_help)
        self.outline_help.hide()
        self.trace_button.setToolTip(self.outline_help.text())
        self.tier.currentIndexChanged.connect(self.refresh_arcs)
        self.view.currentIndexChanged.connect(self.refresh_arcs)
        self.arc.currentIndexChanged.connect(self.select_arc)
        self.tier2_tolerances = {}
        for i, sc in enumerate(gui._view_labels):
            spin = CompactDoubleSpinBox()
            spin.setRange(0, 1000000)
            spin.setDecimals(10)
            spin.setSingleStep(1)
            spin.setSuffix('%')
            spin.setValue(DEFAULT_ALLOWANCES['2'])
            self.tier2_tolerances[i] = spin
            spin.valueChanged.connect(self.invalidate)
        self.allowance_control = QtWidgets.QWidget()
        allowance_layout = QtWidgets.QVBoxLayout(self.allowance_control)
        allowance_layout.setContentsMargins(0, 0, 0, 0)
        allowance_layout.setSpacing(3)
        heading = QtWidgets.QHBoxLayout()
        title = InfoLabel('Extra RMS [% of manual]',
            'A candidate must satisfy RMS ≤ manual RMS × (1 + extra percentage / 100), separately in each '
            'traced view and tier. Larger percentages allow a looser fit. At zero manual RMS, only zero '
            'candidate RMS passes. These are acceptance settings, not measured error bars.')
        font = title.font()
        font.setBold(True)
        title.setFont(font)
        heading.addWidget(title)
        self.allowance_defaults = QtWidgets.QPushButton('Defaults')
        self.allowance_defaults.setToolTip('Set every view to +10% of manual RMS for Tier 1 and +20% for Tier 2.')
        self.allowance_defaults.clicked.connect(self.reset_allowances)
        heading.addWidget(self.allowance_defaults)
        allowance_layout.addLayout(heading)
        allowances = QtWidgets.QGridLayout()
        allowances.setContentsMargins(0, 0, 0, 0)
        allowances.setHorizontalSpacing(3)
        allowances.setVerticalSpacing(2)
        allowances.setAlignment(QtCore.Qt.AlignLeft)
        for column, text in enumerate(('', 'Tier 1', 'Tier 2')):
            description = ('Clear boundary, drawn in cyan. The default +10% allows up to 1.10 times this '
                           'view’s manual RMS.' if column == 1 else
                           'Uncertain boundary, drawn in yellow. The default +20% allows up to 1.20 times '
                           'this view’s manual RMS.')
            allowances.addWidget(InfoLabel(text, description) if column else QtWidgets.QLabel(text), 0, column)
        for row, sc in enumerate(gui._view_labels, 1):
            allowances.addWidget(QtWidgets.QLabel(sc), row, 0)
            for column, spin in enumerate((self.tolerances[row - 1], self.tier2_tolerances[row - 1]), 1):
                spin.setFixedWidth(spin.fontMetrics().horizontalAdvance('100.0%') + 27)
                allowances.addWidget(spin, row, column)
                spin.show()
                spin.setToolTip('')
        allowance_layout.addLayout(allowances)
        self.allowance_help = QtWidgets.QLabel(
            '<b>Candidate RMS ≤ manual RMS × (1 + extra % / 100).</b><br><br>'
            '10% allows up to 1.10 times the RMS of your manual fit. Each traced view and tier uses '
            'its own manual RMS and must pass separately. Larger percentages are more permissive.<br><br>'
            'Defaults: Tier 1 = 10%; Tier 2 = 20%. At zero manual RMS, only zero candidate RMS passes.')
        self.allowance_help.setWordWrap(True)
        policy = self.allowance_help.sizePolicy()
        policy.setHorizontalPolicy(QtWidgets.QSizePolicy.Ignored)
        self.allowance_help.setSizePolicy(policy)
        allowance_layout.addWidget(self.allowance_help)
        self.allowance_help.hide()
        self.allowance_control.setToolTip('')
        for button in self._form.parentWidget().findChildren(QtWidgets.QPushButton):
            if button.text() == 'Clear view':
                button.setText('Clear tier')
        self.edit_controls += [self.tier, self.arc, new, delete, self.assign, self.allowance_defaults,
                               *self.tier2_tolerances.values()]
        self.status.setText('Tier 1: cyan; Tier 2: yellow. Use separate arcs across gaps.')
        self.refresh_arcs()
        canvas = self.gui._figure.canvas
        canvas.mpl_connect('motion_notify_event', self.motion)
        canvas.mpl_connect('button_release_event', self.release)
        canvas.mpl_connect('key_press_event', self.key_press)
        for control in (self.view,self.tier,self.arc):
            control.currentIndexChanged.connect(self.selection_changed)
        self.update_edit_mode()

    def reset_allowances(self):
        for spin in self.tolerances.values():
            spin.setValue(DEFAULT_ALLOWANCES['1'])
        for spin in self.tier2_tolerances.values():
            spin.setValue(DEFAULT_ALLOWANCES['2'])

    def invalidate(self, *args):
        super().invalidate(*args)
        if hasattr(self.gui, '_reference_fit'):
            self.gui._reference_fit.invalidate()
        if hasattr(self.gui, "_deformation"):
            self.gui._deformation.invalidate()
        self.status.setText('Fit or outlines updated. Choose a tier to continue tracing or assigning segments.')

    def import_legacy(self):
        # The original demos/tests can still supply one flat polyline per image.
        if self.outlines:
            for view, points in self.outlines.items():
                self.tier_outlines.setdefault(int(view), {})['1'] = [points]
            self.outlines = {}

    def selection(self):
        return int(self.view.currentData()), self.tier.currentData()

    def arcs_for(self, view, tier):
        return self.tier_outlines.setdefault(view, {}).setdefault(tier, [])

    def refresh_arcs(self, *args):
        self.import_legacy()
        view, tier = self.selection()
        arcs = self.arcs_for(view, tier)
        selected = min(self.selected_arcs.get((view, tier), 0), max(0, len(arcs)-1))
        blocker = QtCore.QSignalBlocker(self.arc)
        self.arc.clear()
        for i, points in enumerate(arcs):
            self.arc.addItem('Arc {} ({} points)'.format(i+1, len(points)), i)
        if arcs:
            self.arc.setCurrentIndex(selected)
        self.selected_arcs[(view, tier)] = selected
        del blocker

    def select_arc(self, *args):
        if self.arc.currentData() is not None:
            self.selected_arcs[self.selection()] = int(self.arc.currentData())

    def selection_changed(self, *unused):
        self.finish_drag()
        if self._selected_point is not None:
            view,tier,arc,node=self._selected_point
            selected_view,selected_tier=self.selection()
            if (view,tier,arc)!=(selected_view,selected_tier,self.selected_arcs.get(self.selection(),0)):
                self._selected_point=None
                self.draw_trace(view)

    def _snapshot(self):
        return copy.deepcopy(dict(tiers=self.tier_outlines, splines=self.outline_splines,
            policy=self.outline_curve_policy, source=self.outline_source_points,
            selected=self.selected_arcs, selection=self.selection(), point=self._selected_point))

    def _remember(self, before):
        self._edit_history.append(before)
        del self._edit_history[:-64]

    def _restore_snapshot(self, state, invalidate=True):
        self.tier_outlines = copy.deepcopy(state['tiers'])
        self.outline_splines = copy.deepcopy(state['splines'])
        self.outline_curve_policy = state['policy']
        self.outline_source_points = copy.deepcopy(state['source'])
        self.selected_arcs = copy.deepcopy(state['selected'])
        point=state.get('point')
        self._selected_point=None
        view, tier = state['selection']
        self._select(view, tier, self.selected_arcs.get((view,tier),0))
        self._selected_point=point
        if self.outline_curve_policy == LINEAR_POLICY and self.trace_button.isChecked():
            blocker=QtCore.QSignalBlocker(self.trace_button)
            self.trace_button.setChecked(False)
            del blocker
            self.update_edit_mode()
        if invalidate:
            self.invalidate()
        for index in range(len(self.gui._images)):
            self.draw_trace(index)

    def _specs_for(self, view, tier):
        specs = self.outline_splines.setdefault(view, {}).setdefault(tier, [])
        count = len(self.arcs_for(view, tier))
        specs.extend([None] * max(0,count-len(specs)))
        del specs[count:]
        return specs

    def _bounds(self, view):
        height,width=self.gui._images[view].data.shape
        return (0.,float(width-1),0.,float(height-1))

    def _curve(self, view, tier, index):
        points=self.arcs_for(view,tier)[index]
        if len(points)<2:
            return None
        specs=self._specs_for(view,tier)
        if specs[index] is None:
            curve=OutlineSpline.from_points(points).bounded(self._bounds(view))
            specs[index]=curve.to_dict()
        else:
            curve=OutlineSpline.from_dict(points,specs[index])
        return curve

    def _set_curve(self, view, tier, index, curve):
        self.arcs_for(view,tier)[index]=curve.points.tolist()
        self._specs_for(view,tier)[index]=curve.to_dict()

    def _enable_splines(self):
        if self.outline_curve_policy == SPLINE_POLICY:
            return
        self.import_legacy()
        before=self._snapshot()
        self.outline_source_points=copy.deepcopy(self.tier_outlines)
        self.outline_splines={}
        for view,groups in self.tier_outlines.items():
            for tier,arcs in groups.items():
                for index,points in enumerate(arcs):
                    if not points:
                        continue
                    cleaned,_=clean_points(points)
                    arcs[index]=cleaned.tolist()
                    if len(cleaned)>=2:
                        self._set_curve(view,tier,index,
                            OutlineSpline.from_points(cleaned).bounded(self._bounds(view)))
                    else:
                        self._specs_for(view,tier)[index]=None
        self.outline_curve_policy=SPLINE_POLICY
        if any(len(arc) for groups in self.tier_outlines.values() for arcs in groups.values() for arc in arcs):
            self._remember(before)
            self.invalidate()
        self.refresh_arcs()
        for view in range(len(self.gui._images)):
            self.draw_trace(view)

    def _select(self, view, tier, arc):
        self.view.setCurrentIndex(self.view.findData(view))
        self.tier.setCurrentIndex(self.tier.findData(tier))
        self.selected_arcs[(view,tier)]=arc
        self.refresh_arcs()
        if self.arc.count():
            self.arc.setCurrentIndex(min(arc,self.arc.count()-1))

    def _pick_radius(self):
        return 8. * float(getattr(self.gui._figure.canvas,'device_pixel_ratio',1.))

    def _hit(self, view, event, handles=True, exclude_tier=None):
        """Pick in display pixels so zoom and image plate scale do not alter radius."""
        query=np.array([event.x,event.y],dtype=float)
        axes=self.gui._axes[view]
        radius=self._pick_radius()
        best=None
        entries=[(tier,index,points) for tier,arcs in self.tier_outlines.get(view,{}).items()
                 for index,points in enumerate(arcs) if points and tier!=exclude_tier]
        selected=self.selection()[1],self.selected_arcs.get(self.selection(),0)
        entries.sort(key=lambda entry:(entry[:2]!=selected,entry[0],entry[1]))
        if handles:
            for tier,index,points in entries:
                display=axes.transData.transform(np.asarray(points))
                distances=np.linalg.norm(display-query,axis=1)
                node=int(np.argmin(distances));distance=float(distances[node])
                if distance<=radius and (best is None or distance<best[0]-1e-9):
                    best=(distance,tier,index,node)
            if best is not None:
                return 'point',best
        for tier,index,points in entries:
            if len(points)<2:
                continue
            if self.outline_curve_policy==SPLINE_POLICY:
                curve=self._curve(view,tier,index)
                values,pixels=curve.dense(count=max(256,len(points)*32))
            else:
                curve=None
                pixels=np.asarray(points,dtype=float)
                values=np.arange(len(points),dtype=float)
            display=axes.transData.transform(pixels)
            directions=np.diff(display,axis=0)
            lengths2=np.sum(directions*directions,axis=1)
            fractions=np.clip(np.einsum('ij,ij->i',query-display[:-1],directions)/np.maximum(lengths2,1e-20),0.,1.)
            projected=display[:-1]+fractions[:,None]*directions
            distances=np.linalg.norm(projected-query,axis=1)
            segment=int(np.argmin(distances));distance=float(distances[segment])
            if distance>radius or (best is not None and distance>=best[0]-1e-9):
                continue
            u=float(values[segment]+fractions[segment]*(values[segment+1]-values[segment]))
            if curve is not None:
                def objective(value):
                    pixel=curve.evaluate(np.array([value]))[0]
                    delta=axes.transData.transform(pixel)-query
                    return float(delta@delta)
                fit=minimize_scalar(objective,bounds=(float(values[segment]),float(values[segment+1])),
                    method='bounded',options=dict(xatol=max(1e-12,(values[-1]-values[0])*1e-10)))
                if fit.success:
                    u=float(fit.x);distance=float(np.sqrt(fit.fun))
            span=(int(np.clip(np.searchsorted(curve.parameters,u,side='right')-1,0,len(points)-2))
                  if curve is not None else int(np.clip(np.floor(u),0,len(points)-2)))
            best=(distance,tier,index,u,span)
        return None if best is None else ('curve',best)

    def _clip_point(self, view, x, y):
        height,width=self.gui._images[view].data.shape
        margin=3*max(height,width)/self.resolution.currentData()
        return np.array([np.clip(x,margin+1e-6,width-1-margin-1e-6),
                         np.clip(y,margin+1e-6,height-1-margin-1e-6)],dtype=float)

    def _linked_endpoints(self, view, tier, arc, node):
        points=self.arcs_for(view,tier)[arc]
        answer=[(tier,arc,node)]
        if node not in (0,len(points)-1):
            return answer
        position=np.asarray(points[node])
        for other_tier,arcs in self.tier_outlines.get(view,{}).items():
            for index,other in enumerate(arcs):
                for endpoint in sorted({0,len(other)-1}):
                    candidate=(other_tier,index,endpoint)
                    if not other or candidate in answer:
                        continue
                    if np.linalg.norm(np.asarray(other[endpoint])-position)<1e-7:
                        answer.append(candidate)
        return answer

    def _sync_endpoint_tangents(self, view, links):
        # Confidence reassignment creates two copies of a junction endpoint.
        # Their tangent directions must remain the same geometric through-line.
        if len(links)!=2:
            return
        curves=[];outgoing=[];speeds=[]
        for tier,arc,node in links:
            curve=self._curve(view,tier,arc)
            if curve is None or node not in (0,len(curve.points)-1):
                return
            neighbor=1 if node==0 else node-1
            direction=curve.points[neighbor]-curve.points[node]
            length=np.linalg.norm(direction)
            if length<1e-10:
                return
            h=abs(curve.parameters[neighbor]-curve.parameters[node])
            curves.append(curve);outgoing.append(direction/length)
            speeds.append(min(max(np.linalg.norm(curve.tangents[node]),length/h),1.5*length/h))
        tangent=outgoing[1]-outgoing[0]
        norm=np.linalg.norm(tangent)
        if norm<1e-10:
            return
        tangent/=norm
        changed={}
        for branch,((tier,arc,node),curve,speed) in enumerate(zip(links,curves,speeds)):
            key=tier,arc
            values=changed.get(key,curve.tangents.copy())
            outward=tangent*speed*(1 if branch==1 else -1)
            values[node]=outward if node==0 else -outward
            changed[key]=values
        for (tier,arc),values in changed.items():
            curve=self._curve(view,tier,arc).with_tangents(values).bounded(self._bounds(view))
            self._set_curve(view,tier,arc,curve)

    def _sync_junctions(self, view):
        visited=set()
        for tier,arcs in self.tier_outlines.get(view,{}).items():
            for index,points in enumerate(arcs):
                for node in sorted({0,len(points)-1}):
                    if not points or (tier,index,node) in visited:
                        continue
                    links=self._linked_endpoints(view,tier,index,node)
                    visited.update(links)
                    self._sync_endpoint_tangents(view,links)

    def _begin_drag(self, view, tier, arc, node, before, changed=False):
        self._select(view,tier,arc)
        self._selected_point=(view,tier,arc,node)
        self._drag=dict(view=view,tier=tier,arc=arc,node=node,before=before,
            base=copy.deepcopy(dict(tiers=self.tier_outlines,splines=self.outline_splines)),
            links=self._linked_endpoints(view,tier,arc,node),changed=changed)
        shape=getattr(self.gui,'_deformation',None)
        if shape is not None:
            shape.timer.stop()
        self.gui._figure.canvas.setFocus(QtCore.Qt.MouseFocusReason)
        self.draw_trace(view)

    def motion(self, event):
        if self._drag is None or self.is_running():
            return
        drag=self._drag;view=drag['view']
        if event.inaxes is not self.gui._axes[view] or event.xdata is None or event.ydata is None:
            return
        point=self._clip_point(view,event.xdata,event.ydata)
        previous_tiers,previous_splines=self.tier_outlines,self.outline_splines
        self.tier_outlines=copy.deepcopy(drag['base']['tiers'])
        self.outline_splines=copy.deepcopy(drag['base']['splines'])
        try:
            for tier,arc,node in drag['links']:
                points=self.arcs_for(view,tier)[arc]
                curve=self._curve(view,tier,arc)
                if curve is None:
                    points[node]=point.tolist()
                else:
                    self._set_curve(view,tier,arc,curve.move(node,point).bounded(self._bounds(view)))
            self._sync_junctions(view)
        except ValueError:
            # A pointer can cross an adjacent anchor. Keep the last valid
            # preview rather than making a zero-length Hermite interval.
            self.tier_outlines,self.outline_splines=previous_tiers,previous_splines
            return
        initial=np.asarray(drag['base']['tiers'][view][drag['tier']][drag['arc']][drag['node']])
        drag['changed']=drag['changed'] or bool(np.linalg.norm(point-initial)>1e-9)
        self.draw_trace(view)

    def finish_drag(self, *unused):
        if self._drag is None:
            return
        drag,self._drag=self._drag,None
        if drag['changed']:
            self._remember(drag['before'])
            self.invalidate()
            self.refresh_arcs()
        else:
            shape=getattr(self.gui,'_deformation',None)
            if shape is not None:
                shape.timer.start()
        self.draw_trace(drag['view'])

    def release(self, event):
        if self._drag is not None:
            self.finish_drag()

    def key_press(self, event):
        key=str(event.key).lower()
        if key in ('escape','esc') and self._drag is not None:
            before=self._drag['before'];self._drag=None
            self._restore_snapshot(before,invalidate=False)
            shape=getattr(self.gui,'_deformation',None)
            if shape is not None:
                shape.timer.start()
            self.status.setText('Drag cancelled; the previous curve was restored.')
            return
        if key in ('delete','backspace') and self.trace_button.isChecked() and not self.is_running():
            self.finish_drag()
            self.delete_selected_point()

    def delete_selected_point(self):
        if self._selected_point is None:
            return
        view,tier,arc,node=self._selected_point
        before=self._snapshot()
        links=self._linked_endpoints(view,tier,arc,node)
        affected={}
        for other_tier,index,point in links:
            affected.setdefault((other_tier,index),set()).add(point)
        for (other_tier,index),nodes in affected.items():
            points=self.arcs_for(view,other_tier)[index]
            for point in sorted(nodes,reverse=True):
                if 0<=point<len(points):
                    del points[point]
            if len(points)>=2:
                self._set_curve(view,other_tier,index,
                    OutlineSpline.from_points(points).bounded(self._bounds(view)))
            else:
                self._specs_for(view,other_tier)[index]=None
        self._selected_point=None
        self._remember(before);self.invalidate();self.refresh_arcs();self.draw_trace(view)

    def stop_editing(self):
        self.finish_drag()
        super().stop_editing()

    def set_running(self, active):
        if active:
            self.stop_editing()
        super().set_running(active)

    def navigation_mode_changed(self):
        super().navigation_mode_changed()
        if self.gui._figure.canvas.toolbar.mode:
            self.status.setText('Navigation active. Choose Edit spline to resume editing.')
        elif not self.trace_button.isChecked() and not self.assign.isChecked():
            self.status.setText('Viewing only. Choose Edit spline to adjust the outline.')

    def update_edit_mode(self):
        super().update_edit_mode()
        self.trace_button.setText('Stop editing' if self.trace_button.isChecked() else 'Edit spline')
        if self.trace_button.isChecked():
            self.mode_label.setText('Mode: SPLINE EDITING — ON')

    def new_arc(self):
        if self.is_running():
            return
        self.finish_drag()
        self._enable_splines()
        before=self._snapshot()
        view,tier=self.selection()
        arcs=self.arcs_for(view,tier);arcs.append([])
        self._specs_for(view,tier)
        self.selected_arcs[(view,tier)]=len(arcs)-1
        self._selected_point=None
        self._remember(before);self.refresh_arcs();self.invalidate()
        self.trace_button.setChecked(True)

    def delete_arc(self):
        if self.is_running():
            return
        self.finish_drag()
        view,tier=self.selection();arcs=self.arcs_for(view,tier)
        if not arcs:
            return
        before=self._snapshot();index=self.selected_arcs.get((view,tier),0)
        specs=self._specs_for(view,tier)
        arcs.pop(index);specs.pop(index)
        self._selected_point=None
        self._remember(before);self.refresh_arcs();self.invalidate();self.draw_trace(view)

    def toggle_trace(self, active):
        if not active:
            self.finish_drag()
        if active and hasattr(self.gui,'_view_controls'):
            self.gui._view_controls.actions['traced_outlines'].setChecked(True)
        super().toggle_trace(active)
        if active:
            self._enable_splines()
            self.status.setText('Click the smooth curve to insert a point; drag a point to move it. '
                'Click empty space to extend the selected arc. Right-click or Stop editing finishes.')
        else:
            self.status.setText('Spline editing stopped. Choose Edit spline to move or add points.')
        self.update_edit_mode()

    def toggle_assign(self, active):
        self.finish_drag()
        if active:
            if hasattr(self.gui,'_view_controls'):
                self.gui._view_controls.actions['traced_outlines'].setChecked(True)
            self.prepare_editing()
            self.trace_button.setChecked(False)
            self.status.setText('Select the destination tier, then click a curved segment in the other tier. '
                'Its geometry is kept. Right-click or Stop assigning segments finishes.')
        else:
            self.status.setText('Assignment stopped. Choose Edit spline to adjust the outline.')
        self.update_edit_mode()

    def click(self, event):
        if self.is_running():
            return
        if event.button==3:
            self.stop_editing();return
        if event.button!=1 or event.inaxes not in self.gui._axes:
            return
        if getattr(self.gui._figure.canvas.toolbar,'mode',''):
            return
        self.finish_drag()
        self.import_legacy()
        view=self.gui._axes.index(event.inaxes)
        self.view.setCurrentIndex(view)
        if self.assign.isChecked():
            self.assign_segment(view,event);return
        if not self.trace_button.isChecked():
            return
        self._enable_splines()
        if event.xdata is None or event.ydata is None:
            return
        h,w=self.gui._images[view].data.shape
        margin=3*max(h,w)/self.resolution.currentData()
        if not (margin<event.xdata<w-1-margin and margin<event.ydata<h-1-margin):
            self.status.setText('Edit inside the image, away from its cropped edge.');return
        before=self._snapshot()
        hit=self._hit(view,event)
        if hit is not None:
            kind,record=hit
            _,tier,index=record[:3]
            if kind=='point':
                node=record[3];changed=False
            else:
                curve,node=self._curve(view,tier,index).insert(record[3])
                self._set_curve(view,tier,index,curve);changed=True
            self._begin_drag(view,tier,index,node,before,changed)
            self.refresh_arcs()
            return
        tier=self.tier.currentData();arcs=self.arcs_for(view,tier)
        if not arcs:
            arcs.append([])
        index=min(self.selected_arcs.get((view,tier),0),len(arcs)-1)
        points=arcs[index]
        point=[float(event.xdata),float(event.ydata)]
        if points and np.linalg.norm(np.asarray(points[-1])-point)<1e-7:
            return
        if len(points)>=2:
            curve=self._curve(view,tier,index).append(point).bounded(self._bounds(view))
            self._set_curve(view,tier,index,curve)
        else:
            points.append(point)
            if len(points)==2:
                self._set_curve(view,tier,index,
                    OutlineSpline.from_points(points).bounded(self._bounds(view)))
            else:
                self._specs_for(view,tier)[index]=None
        self._begin_drag(view,tier,index,len(self.arcs_for(view,tier)[index])-1,before,True)
        self.refresh_arcs()

    def assign_segment(self, view, event):
        target=self.tier.currentData()
        hit=self._hit(view,event,handles=False,exclude_tier=target)
        if hit is None:
            self.status.setText('Click nearer a curve segment in the other tier.');return
        _,record=hit
        _,source,index,_,segment=record
        before=self._snapshot()
        if self.outline_curve_policy==SPLINE_POLICY:
            curve=self._curve(view,source,index)
            arcs=self.arcs_for(view,source);specs=self._specs_for(view,source)
            pieces=[]
            if segment>=1:
                pieces.append(curve.slice(0,segment))
            if len(curve.points)-segment-1>=2:
                pieces.append(curve.slice(segment+1,len(curve.points)-1))
            arcs[index:index+1]=[p.points.tolist() for p in pieces]
            specs[index:index+1]=[p.to_dict() for p in pieces]
            moved=curve.slice(segment,segment+1)
            destination=self.arcs_for(view,target)
            destination.append(moved.points.tolist())
            self._specs_for(view,target)[-1]=moved.to_dict()
        else:
            move_segment(self.tier_outlines[view],source,index,segment,target)
            self.outline_splines={}
        self.selected_arcs[(view,target)]=len(self.arcs_for(view,target))-1
        self._selected_point=None
        self._remember(before);self.refresh_arcs();self.invalidate();self.draw_trace(view)
        self.status.setText('Segment assigned to Tier {} without changing the curve.'.format(target))

    def draw_trace(self, view):
        self.import_legacy()
        for key in list(self.lines):
            if (key[0] if isinstance(key,tuple) else key)==view:
                self.lines.pop(key).remove()
        axes=self.gui._axes[view]
        for tier,arcs in self.tier_outlines.get(view,{}).items():
            for index,points in enumerate(arcs):
                if not points:
                    continue
                xy=np.asarray(points,dtype=float)
                if self.outline_curve_policy==SPLINE_POLICY and len(points)>=2:
                    _,pixels=self._curve(view,tier,index).dense(count=max(256,len(points)*32))
                else:
                    pixels=xy
                self.lines[(view,tier,index)]=axes.plot(pixels[:,0],pixels[:,1],'-',
                    color=COLORS[tier],lw=1.3,scalex=False,scaley=False,zorder=5)[0]
                self.lines[(view,tier,index,'handles')]=axes.plot(xy[:,0],xy[:,1],'o',
                    color=COLORS[tier],ms=4,scalex=False,scaley=False,zorder=6)[0]
        if self._selected_point is not None and self._selected_point[0]==view:
            _,tier,index,node=self._selected_point
            arcs=self.arcs_for(view,tier)
            if index<len(arcs) and node<len(arcs[index]):
                point=arcs[index][node]
                self.lines[(view,'selected')]=axes.plot([point[0]],[point[1]],'o',
                    markerfacecolor='white',markeredgecolor=COLORS[tier],ms=7,
                    scalex=False,scaley=False,zorder=7)[0]
        if hasattr(self.gui,'_view_controls'):
            self.gui._view_controls.apply_overlays()
        self.gui._figure.canvas.draw_idle()

    def edit_trace(self, clear):
        if self.is_running():
            return
        self.finish_drag()
        self.import_legacy()
        if not clear and self._edit_history:
            state=self._edit_history.pop()
            self._restore_snapshot(state)
            self.status.setText('Undid one outline edit.')
            return
        view,tier=self.selection();arcs=self.arcs_for(view,tier)
        if not arcs:
            return
        before=self._snapshot()
        if clear:
            arcs.clear();self.outline_splines.setdefault(view,{})[tier]=[]
        else:
            index=self.selected_arcs.get((view,tier),0)
            if not arcs[index]:
                return
            points=arcs[index];points.pop()
            if self.outline_curve_policy==SPLINE_POLICY and len(points)>=2:
                self._set_curve(view,tier,index,
                    OutlineSpline.from_points(points).bounded(self._bounds(view)))
            else:
                self._specs_for(view,tier)[index]=None
        self._selected_point=None
        self._remember(before);self.refresh_arcs();self.invalidate();self.draw_trace(view)

    def annotation_payload(self):
        self.finish_drag()
        self.import_legacy()
        from .image_transfer import image_view_state
        image_limits, image_regions = image_view_state(self.gui)
        payload = dict(format=('gcs-outlines-v5' if self.outline_curve_policy==SPLINE_POLICY else 'gcs-outlines-v4'), epoch_utc=self.gui._date.isoformat()+'Z', score_unit=PHYSICAL_UNIT, allowance_mode=PERCENT_ALLOWANCE,
            outline_coordinate_unit='native_image_pixels',
            distance_geometry={str(i): ProjectedDistance(image).provenance() for i,image in enumerate(self.gui._images)},
            migration=self.annotation_migration, images=self.image_identity(),
            observations=self.gui._observations,
            views=[dict(spacecraft=sc, coronagraph=detector) for sc, detector in
                   zip(self.gui._spacecraft, self.gui._view_detectors)],
            reference=self.gui.get_params_dict(), tier_outlines=self.tier_outlines,
            image_display=self.gui.image_display_settings(),
            image_limits=image_limits, image_regions_rsun=image_regions,
            tier_tolerances={str(i): {'1': s.value(), '2': self.tier2_tolerances[i].value()}
                             for i, s in self.tolerances.items()},
            search_settings=dict(scales={k:s.value() for k,s in self.scales.items()},
                multiplier=self.multiplier.value(), exponent=self.exponent.value(), seed=self.seed.value(),
                cpus=self.cpus.value(),
                target_accepted=self.target_accepted.value(),
                resolution=self.resolution.currentData(), mesh_density=self.mesh_density.currentData(),
                sampling=self.sampling.currentData(), broad_fraction=self.broad_fraction.value()),
            rule='Each view/tier RMS <= its frozen manual RMS * (1 + extra_percent / 100).')
        if self.outline_curve_policy==SPLINE_POLICY:
            # Materialize every completed curve before saving: display and
            # scoring then share exactly the same parameter/tangent arrays.
            for view,groups in self.tier_outlines.items():
                for tier,arcs in groups.items():
                    self._specs_for(view,tier)
                    for index,points in enumerate(arcs):
                        if len(points)>=2:
                            self._curve(view,tier,index)
                        else:
                            self._specs_for(view,tier)[index]=None
            payload.update(curve_inputs(dict(outline_curve_policy=SPLINE_POLICY,
                                            outline_splines=self.outline_splines)))
            if self.outline_source_points is not None:
                payload['outline_source_points']=copy.deepcopy(self.outline_source_points)
        if getattr(self, 'outline_registration', None) is not None:
            payload['outline_registration'] = copy.deepcopy(self.outline_registration)
        reference_fit = getattr(self.gui, '_reference_fit', None)
        if reference_fit is not None:
            payload['reference_fit_settings'] = reference_fit.settings()
            report = reference_fit.saved_report(payload)
            if report is not None:
                payload['reference_fit'] = report
        return copy.deepcopy(payload)

    def save_traces(self):
        filename, _ = QtWidgets.QFileDialog.getSaveFileName(self.gui, 'Save tiered traces and manual fit',
                                                         'gcs_tiered_traces.json', 'JSON (*.json)')
        if filename:
            try:
                Path(filename).write_text(json.dumps(self.annotation_payload(),indent=2,allow_nan=False))
                self.status.setText('Saved both tiers and the manual reference.')
            except Exception as exc:
                QtWidgets.QMessageBox.warning(self.gui,'Cannot save traces',str(exc))

    def restore_annotations(self, payload):
        if payload.get('format') not in ('gcs-outlines-v1','gcs-outlines-v2','gcs-outlines-v3','gcs-outlines-v4','gcs-outlines-v5') or payload.get('images') != self.image_identity():
            raise ValueError('Traces do not match these exact images and metadata, or the format is unsupported.')
        curve_options = curve_inputs(payload)
        spline = bool(curve_options)
        if spline != (payload['format']=='gcs-outlines-v5'):
            raise ValueError('Spline outlines require the gcs-outlines-v5 format and an explicit curve policy.')
        reference = payload['reference']
        if model_kind(reference) != model_kind(self.gui.get_params_dict()):
            # Observational curves are portable between reference families when
            # image identity matches. Keep this workspace's model and parameters,
            # and discard search controls from the other model.
            payload = copy.deepcopy(payload)
            reference = payload['reference'] = self.gui.get_params_dict().copy()
            payload['search_settings'] = {}
        if set(reference) != set(self.gui.get_params_dict()):
            raise ValueError('Invalid reference parameter names.')
        reference = self.gui.validate_gcs_parameters(reference)
        legacy = payload['format'] == 'gcs-outlines-v1'
        tiers = {int(k): {'1':[copy.deepcopy(v)]} for k,v in payload['outlines'].items() if len(v)} if legacy else {
            int(k): {str(t): copy.deepcopy(arcs) for t,arcs in v.items()} for k,v in payload['tier_outlines'].items()}
        for view, groups in tiers.items():
            if not 0 <= view < len(self.gui._images) or any(t not in TIERS for t in groups):
                raise ValueError('Invalid view or tier in annotation file.')
            h,w = self.gui._images[view].data.shape
            for arcs in groups.values():
                for arc in arcs:
                    if not len(arc):
                        continue
                    xy = np.asarray(arc,dtype=float)
                    registered = payload.get('outline_registration', {}).get('method') == 'sun_plane_wcs'
                    if (xy.ndim != 2 or xy.shape[1] != 2 or not np.isfinite(xy).all() or
                            (not registered and ((xy < 0).any() or (xy[:,0] >= w).any() or (xy[:,1] >= h).any()))):
                        raise ValueError('Invalid or out-of-image annotation coordinates.')
        splines={}
        if spline:
            raw_specs=curve_options['outline_splines']
            for view,groups in raw_specs.items():
                if int(view) not in tiers or any(tier not in tiers[int(view)] for tier in groups):
                    raise ValueError('Spline metadata refers to a missing view or tier.')
                for tier,specs in groups.items():
                    if len(specs)!=len(tiers[int(view)][tier]):
                        raise ValueError('Spline metadata must match the number of arcs.')
            for view,groups in tiers.items():
                for tier,arcs in groups.items():
                    specs=raw_specs.get(str(view),{}).get(tier,[None]*len(arcs))
                    curves=[]
                    for arc,spec in zip(arcs,specs):
                        if len(arc)<2:
                            if spec is not None:
                                raise ValueError('Incomplete arcs cannot carry a spline specification.')
                            curves.append(None)
                        else:
                            curve=OutlineSpline.from_dict(arc,spec)
                            if spec is None:
                                curve=curve.bounded(self._bounds(view))
                            curves.append(curve.to_dict())
                    splines.setdefault(view,{})[tier]=curves
        percent = payload['format'] in ('gcs-outlines-v4','gcs-outlines-v5')
        if allowance_mode(payload) != (PERCENT_ALLOWANCE if percent else ABSOLUTE_ALLOWANCE):
            raise ValueError('Saved allowance mode does not match its annotation version.')
        physical = payload['format'] in ('gcs-outlines-v3', 'gcs-outlines-v4', 'gcs-outlines-v5')
        if physical and (payload.get('score_unit') != PHYSICAL_UNIT or
                         payload.get('outline_coordinate_unit') != 'native_image_pixels'):
            raise ValueError('Unsupported saved outline coordinate or distance units.')
        settings = {str(v):dict(a) for v,a in payload.get('tier_tolerances',{}).items()}
        # Validate the saved units before conversion or changes to GUI state.
        maximum_allowance = 1000000 if percent else (100 if physical else 1000)
        for view, allowances in settings.items():
            if int(view) not in self.tolerances or any(t not in TIERS or not np.isfinite(v) or
                    not 0 <= v <= maximum_allowance for t,v in allowances.items()):
                raise ValueError('Invalid saved tier allowance.')
        migration = payload.get('migration') if physical else None
        if not physical and settings:
            factors = {view: ProjectedDistance(self.gui._images[int(view)]).legacy_pixel_scale()
                       for view in settings}
            settings = {view:{tier:value*factors[view] for tier,value in allowances.items()}
                        for view,allowances in settings.items()}
            migration = dict(source_format=payload['format'], source_unit='native_image_pixels',
                             rsun_per_pixel=factors, original_tier_tolerances=payload['tier_tolerances'],
                             note='Exact similarity WCS conversion; coordinates and original files retained.')

        search = payload.get('search_settings',{})
        if 'cpus' in search and (not isinstance(search['cpus'], int) or search['cpus'] < 1):
            raise ValueError('Saved CPU count must be a positive integer.')
        numeric_controls = dict(multiplier=self.multiplier, exponent=self.exponent,
                                seed=self.seed, broad_fraction=self.broad_fraction,
                                target_accepted=self.target_accepted)
        if 'target_accepted' in search and type(search['target_accepted']) is not int:
            raise ValueError('Saved accepted-fit target must be a positive integer.')
        combo_controls = dict(resolution=self.resolution, mesh_density=self.mesh_density,sampling=self.sampling)
        for key,control in numeric_controls.items():
            if key in search and (not np.isfinite(search[key]) or not control.minimum() <= search[key] <= control.maximum()):
                raise ValueError('Saved search setting outside limits: '+key)
        for key,control in combo_controls.items():
            if key in search and control.findData(search[key]) < 0:
                raise ValueError('Unknown saved search setting: '+key)
        for key,value in search.get('scales',{}).items():
            if key not in self.scales or not np.isfinite(value) or not self.scales[key].minimum() <= value <= self.scales[key].maximum():
                raise ValueError('Invalid saved search scale.')
        if not percent and settings:
            # Convert each old additive allowance using its own saved manual
            # baseline and scoring resolution, preserving that RMS threshold.
            images = dict(enumerate(self.gui._images))
            absolute = {str(i): {'1': .05, '2': .20} for i in images}
            for view, values in settings.items():
                absolute[view].update(values)
            config = dict(score_unit=PHYSICAL_UNIT, tier_outlines=tiers, tier_tolerances=absolute)
            config.update(curve_options)
            traced = any(len(arc) for groups in tiers.values() for arcs in groups.values() for arc in arcs)
            checks = prepare_checks(config, images) if traced else []
            boundaries = project_boundaries(reference, self.gui._date,
                {c['view']: images[c['view']] for c in checks},
                search.get('resolution', self.resolution.currentData()),
                search.get('mesh_density', self.mesh_density.currentData())) if checks else {}
            baseline = {c['key']: check_error(c, boundaries[c['view']]) for c in checks}
            settings = {str(i): dict(DEFAULT_ALLOWANCES) for i in images}
            for check in checks:
                error = baseline[check['key']]
                if not np.isfinite(error) or error < 0:
                    raise ValueError('Saved manual RMS must be finite and nonnegative.')
                if error == 0 and check['allowance'] > 0:
                    raise ValueError('A positive absolute allowance with zero manual RMS cannot be converted '
                                     'to a percentage. Choose percentage allowances in a new session.')
                value = 100 * check['allowance'] / error if error else 0.
                if not np.isfinite(value) or value > 1000000:
                    raise ValueError('Converted RMS allowance exceeds the percentage control range.')
                settings[str(check['view'])][check['tier']] = value
            migration = dict(migration or {}, allowance_conversion=dict(
                source_format=payload['format'], source_mode=ABSOLUTE_ALLOWANCE,
                absolute_allowances_rsun=absolute, manual_rms=baseline,
                conversion='extra_percent = 100 * absolute_allowance_rsun / saved_manual_rms'))
        self.finish_drag()
        self.stop_editing()
        self.gui.restore_image_display(payload.get('image_display'))
        self.outlines = {}
        for artist in self.lines.values():
            artist.remove()
        self.lines = {}
        self.annotation_migration = migration
        self.outline_registration = copy.deepcopy(payload.get('outline_registration'))
        self.tier_outlines = tiers
        self.outline_curve_policy=SPLINE_POLICY if spline else LINEAR_POLICY
        self.outline_splines=splines
        self.outline_source_points=copy.deepcopy(payload.get('outline_source_points')) if spline else None
        self._edit_history=[]
        self._selected_point=None
        self.selected_arcs = {}
        self.reset_allowances()
        self.gui.set_gcs_parameters(reference)
        for view, allowance in settings.items():
            if '1' in allowance:
                self.tolerances[int(view)].setValue(allowance['1'])
            if '2' in allowance:
                self.tier2_tolerances[int(view)].setValue(allowance['2'])
        for key,control in numeric_controls.items():
            if key in search:
                control.setValue(search[key])
        for key,control in combo_controls.items():
            if key in search:
                control.setCurrentIndex(control.findData(search[key]))
        for key,value in search.get('scales',{}).items():
            self.scales[key].setValue(value)
        if 'cpus' in search:
            self.cpus.setValue(min(search['cpus'], self.cpus.maximum()))
        for view in tiers:
            self.draw_trace(view)
        self.refresh_arcs()
        self.invalidate()
        self.status.setText('Previous outlines loaded into Tier 1. Assign less-certain segments to Tier 2.'
                            if legacy else 'Restored the manual fit and both outline tiers.' +
                            (' Saved RMS allowances converted to equivalent percentages.' if not percent and settings else ''))
        if hasattr(self.gui, '_reference_fit'):
            self.gui._reference_fit.restore_report(payload)
        return legacy

    def load_traces(self):
        filename,_ = QtWidgets.QFileDialog.getOpenFileName(self.gui,'Load traces and fit','','JSON (*.json)')
        if filename:
            try:
                self.restore_annotations(json.loads(Path(filename).read_text()))
            except Exception as exc:
                QtWidgets.QMessageBox.warning(self.gui,'Cannot load traces',str(exc))

    def make_config(self):
        payload = self.annotation_payload()
        config = dict(score_unit=PHYSICAL_UNIT, allowance_mode=PERCENT_ALLOWANCE,
            reference=(self.gui._ensemble.search_reference() if hasattr(self.gui, '_ensemble') else payload['reference']),
            tier_outlines=payload['tier_outlines'],
            annotation_migration=payload['migration'],
            tier_tolerances=payload['tier_tolerances'],
            scales={k:s.value() for k,s in self.scales.items()}, scale_sources=self.scale_sources,
            multiplier=self.multiplier.value(), exponent=self.exponent.value(), seed=self.seed.value(),
            cpus=self.cpus.value(),
            target_accepted=self.target_accepted.value(),
            max_proposals=max(DEFAULT_MAX_PROPOSALS, 2 ** self.exponent.value()),
            resolution=self.resolution.currentData(), mesh_density=self.mesh_density.currentData(),
            date=self.gui._date.isoformat(), sampling=self.sampling.currentData(),
            broad_fraction=self.broad_fraction.value()/100., history_path=str(DEFAULT_HISTORY),
            image_identity=payload['images'], views=payload['views'],
            observations=payload['observations'],
            running_difference=bool(self.gui._runndiff),
            geometry_mesh=dict(straight=STRAIGHT*self.mesh_density.currentData(),
                               front=FRONT*self.mesh_density.currentData(), circle=CIRCLE*self.mesh_density.currentData()),
            acceptance_rule=payload['rule'],
            score='Arclength-weighted RMS observed-to-model distance in projected solar radii, pooled over separate arcs within each view/tier.',
            interpretation='Proposal-dependent compatibility ranges, not calibrated confidence intervals.')
        config.update(curve_inputs(payload))
        config['geometry_policy'] = CONE_POLICY if is_cone(config['reference']) else GCS_GEOMETRY_POLICY
        return config

    def describe_scores(self, baseline, checks):
        lines = ['Manual RMS / allowed RMS [projected RSun]:']
        for c in checks:
            error = baseline[c['key']]
            unit = '% of manual' if allowance_mode(c) == PERCENT_ALLOWANCE else ' RSun'
            lines.append('{} Tier {}: {:.5f} / {:.5f} (+{:g}{})'.format(
                self.gui._view_labels[c['view']], c['tier'], error, allowed_rms(c, error), c['allowance'], unit))
        return lines

    def preview(self):
        try:
            config = self.make_config()
            checks = prepare_checks(config, dict(enumerate(self.gui._images)))
            images = {c['view']:self.gui._images[c['view']] for c in checks}
            b = project_boundaries(config['reference'],self.gui._date,images,config['resolution'],config['mesh_density'])
            baseline = {c['key']:check_error(c,b[c['view']]) for c in checks}
            b = display_boundaries(config['reference'], self.gui._date, dict(enumerate(self.gui._images)),
                config['resolution'], config['mesh_density'], existing=b)
            self.invalidate()
            for view,xy in b.items():
                self.overlays.append(self.gui._axes[view].plot(xy[:,0],xy[:,1],'.',
                    scalex=False,scaley=False,**MANUAL_OUTLINE_STYLE)[0])
            self.report.setPlainText('\n'.join(self.describe_scores(baseline,checks)))
            self.status.setText('Each tier allows its own selected percentage above its manual RMS. Both must pass separately.')
            self.gui._figure.canvas.draw_idle()
        except (ValueError,FloatingPointError) as exc:
            QtWidgets.QMessageBox.warning(self.gui,'Cannot score tiers',str(exc))

    def start(self):
        if self.is_running():
            return
        try:
            config = self.make_config()
            checks = prepare_checks(config, dict(enumerate(self.gui._images)))
            p = config['reference']
            from .deformation import validate_reference
            validate_reference(p)
            validate_candidate_design(config)
        except (ValueError,OSError) as exc:
            QtWidgets.QMessageBox.warning(self.gui,'Cannot start tiered search',str(exc))
            return
        self.trace_button.setChecked(False)
        self.assign.setChecked(False)
        self.invalidate()
        self.set_running(True)
        images = {c['view']:self.gui._images[c['view']] for c in checks}
        self.worker = SearchWorker(config,images,self.gui._date,self.gui,
                                   display_images=dict(enumerate(self.gui._images)))
        self.begin_live_histograms(config)
        if hasattr(self.gui, '_ensemble'):
            self.gui._ensemble.begin_gcs_search(config)
            self.worker.accepted_fit.connect(self.gui._ensemble.append_gcs_sample)
            self.worker.progress_counts.connect(self.gui._ensemble.update_search_counts)
        self.worker.progress.connect(self.set_search_status)
        self.worker.preview_ready.connect(self.queue_preview)
        self.worker.accepted_fit.connect(self.queue_histogram_sample)
        self.worker.completed.connect(self.finished)
        self.worker.failed.connect(self.failed)
        self.worker.finished.connect(lambda:self.set_running(False))
        self.set_search_status('Fits tried: 0 | Accepted: 0 / {}\nPreparing the manual reference and search...'
                               .format(self.target_accepted.value()))
        self.worker.start()

    def finished(self,result):
        self.result = result
        self.stop_live_histograms()
        self.export_button.setEnabled(True)
        self.clear_ensemble_button.setEnabled(not self.is_running())
        self.finish_overlay_preview(result)
        lines = self.describe_scores(result['reference_scores'],result['score_components'])
        if allowance_mode(result['config']) == ABSOLUTE_ALLOWANCE:
            lines.append('Saved search used absolute allowances; controls show equivalent percentages for its manual fit.')
        lines.append('Each view/tier must pass; good Tier 2 agreement cannot offset a Tier 1 failure.')
        lines.append('Parameter: manual | median | accepted min..max')
        for key,stats in result['summary'].items():
            lines.append('{}: {:.3f} | {:.3f} | {:.3f}..{:.3f}'.format(key,result['config']['reference'][key],
                stats['median'],stats['min'],stats['max']))
        if result['search_edges']:
            lines.append('Accepted fits near search bounds: '+', '.join(result['search_edges']))
        lines.append('Compatibility summaries only; not calibrated confidence intervals.')
        self.report.setPlainText('\n'.join(lines))
        self.set_search_status(completion_status(result) + ' Green: GCS ensemble. Ensemble outlines are controlled in View.')
        self.gui.update_parameter_histograms(result)
        self.gui._figure.canvas.draw_idle()
        if hasattr(self.gui, '_ensemble'):
            self.gui._ensemble.gcs_finished(result)

"""CPU geometry, masking and loss properties for the two direct champion decoders."""
import copy
import math

import pytest
import torch

from nfl_pass_frame import PassFrameModel, frame_inputs


@pytest.fixture(scope='module', autouse=True)
def threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


SMALL = dict(hidden_dim=16, horizon=6, feature_multiplier=2, decoder_dim=4, layers=2, heads=4, dropout=0.)


def play():
    dtype = torch.float64
    actors = torch.tensor([[True, True, True, False]])
    times = torch.ones(1, 20, dtype=torch.bool)
    times[:, [0, 1, 10, 18, 19]] = False
    # Rows: targeted receiver, defender, passer, padding. At final observed
    # frame 17 the pass vector is (3,4); receiver minus defender is (4,3).
    end = torch.tensor([[54.,33.], [50.,30.], [47.,26.], [999.,999.]], dtype=dtype)
    pos = end[:,None] + (torch.arange(20, dtype=dtype)[None,:,None]-17) * torch.tensor([.1,-.1],dtype=dtype)
    pos = pos[None].contiguous()
    static = torch.zeros(1,4,12,dtype=dtype)
    static[0,torch.arange(3),[1,0,2]] = 1
    static[:,:,:][0,:3,4:6] = torch.tensor([.75,-1.])
    return dict(player_mask=actors, history_mask=times, static=static, positions=pos,
                velocities=torch.tensor([2.,-1.],dtype=dtype).expand_as(pos).clone(),
                orientation=torch.tensor([0.,1.],dtype=dtype).expand_as(pos).clone(),
                ball=torch.tensor([[50.,30.]],dtype=dtype),
                field_axes=torch.eye(2,dtype=dtype)[None],
                field_corners=torch.tensor([[[0,0],[120,0],[120,53.3],[0,53.3]]],dtype=dtype),
                target_mean=torch.tensor([.4,-1.],dtype=dtype), target_std=torch.tensor([2.,5.],dtype=dtype),
                requested_player_mask=torch.tensor([[True,True,False,False]]), forecast_horizon=torch.tensor([4]))


def presented(batch, matrix, offset):
    out = dict(batch)
    for name in ('positions','ball','field_corners'):
        out[name] = batch[name] @ matrix.T + offset
    for name in ('velocities','orientation','field_axes'):
        out[name] = batch[name] @ matrix.T
    return out


def physical(model, batch):
    return model(batch)['mean']*batch['target_std'] + batch['target_mean']


def test_known_345_projection_all_ten_channels_and_static_field():
    b = play(); d = frame_inputs(b, 'pass')
    expected = torch.tensor([[.6,.8],[-.8,.6]],dtype=torch.float64)
    torch.testing.assert_close(d['basis'][0],expected)
    # Facing (0,1) becomes (.8,.6), velocity (2,-1) becomes (.4,-2.2).
    # For defender at origin the receiver offset becomes (4.8,-1.4).
    x = torch.tensor([0,0,.6,.8,0,0,4.8/25,-1.4/25,-2.2/5,.4/5],dtype=torch.float64)
    torch.testing.assert_close(d['dynamic'][0,1,17],x)
    expected_receiver = torch.tensor([4.8,-1.4],dtype=torch.float64)/25
    torch.testing.assert_close(d['dynamic'][0,0,17,:2],expected_receiver)
    torch.testing.assert_close(d['dynamic'][0,0,17,4:6],-expected_receiver)
    torch.testing.assert_close(d['static'][0,0,10:],expected_receiver)
    torch.testing.assert_close(d['static'][0,:3,6:8], torch.tensor([-.2,0.],dtype=torch.float64).expand(3,2))
    assert torch.equal(d['static'][0,:3,:6],b['static'][0,:3,:6])
    assert not d['static'][...,8:10].any()
    # Sideline midpoints and goal lines, represented as local points with the
    # field axes providing their directions. Recover their physical locations.
    lines = (d['field'][0,4:].reshape(4,2)*60) @ expected + b['ball']
    torch.testing.assert_close(lines,torch.tensor([[60.,0.],[60.,53.3],[10.,26.65],[110.,26.65]],dtype=torch.float64))
    torch.testing.assert_close(d['field'][0,:4].reshape(2,2) @ expected,torch.eye(2,dtype=torch.float64))


def test_field_control_translates_only_even_under_rotation_augmentation():
    b = play(); mat = torch.tensor([[0.,-1.],[1.,0.]],dtype=torch.float64)
    alt = presented(b,mat,torch.tensor([40.,-3.]))
    field = frame_inputs(alt,'field')
    assert torch.equal(field['basis'][0],torch.eye(2,dtype=torch.float64))
    torch.testing.assert_close(field['dynamic'][0,0,17,:2],torch.tensor([-3.,4.],dtype=torch.float64)/25)
    torch.testing.assert_close(field['field'][0,:4].reshape(2,2),alt['field_axes'][0])
    assert not torch.allclose(field['dynamic'],frame_inputs(b,'field')['dynamic'])


@pytest.mark.parametrize('reflect',[False,True])
@pytest.mark.parametrize('coincident',[False,True])
def test_pass_scene_reexpression_preserves_features_and_transforms_entire_forecast(reflect,coincident):
    b = play()
    if coincident:
        b['ball'] = b['positions'][:,2,17].clone()
    a=.73; mat=torch.tensor([[math.cos(a),-math.sin(a)],[math.sin(a),math.cos(a)]],dtype=torch.float64)
    if reflect:
        mat[0].neg_()
    other=presented(b,mat,torch.tensor([-13.,8.],dtype=torch.float64))
    x,y=frame_inputs(b,'pass'),frame_inputs(other,'pass')
    for k in ('field','dynamic','static'):
        torch.testing.assert_close(x[k],y[k],rtol=1e-11,atol=2e-12)
    assert x['coincident'].item() == y['coincident'].item() == coincident
    if coincident:
        torch.testing.assert_close(y['basis'][:,0],other['field_axes'][:,0])
    model=PassFrameModel(**SMALL).double().eval()
    with torch.no_grad():
        actual=physical(model,other)[b['player_mask']]
        expected=physical(model,b)[b['player_mask']] @ mat.T
    torch.testing.assert_close(actual,expected,rtol=2e-11,atol=3e-12)


@pytest.mark.parametrize('mode',['pass','field'])
def test_geometry_changes_when_field_alone_moves_and_when_actor_order_changes(mode):
    b=play(); d=frame_inputs(b,mode)
    shifted=dict(b,field_corners=b['field_corners']+torch.tensor([16.,0.]))
    alt=frame_inputs(shifted,mode)
    assert torch.equal(d['dynamic'],alt['dynamic']) and torch.equal(d['static'],alt['static'])
    assert not torch.equal(d['field'],alt['field'])
    model=PassFrameModel(**SMALL,frame=mode).double().eval()
    assert not torch.allclose(model(b)['mean'][b['player_mask']],model(shifted)['mean'][b['player_mask']])
    order=[3,1,0,2]; perm=dict(b)
    for k in ('positions','velocities','orientation','player_mask','static','requested_player_mask'):
        perm[k]=b[k][:,order]
    torch.testing.assert_close(model(perm)['mean'],model(b)['mean'][:,order])


@pytest.mark.parametrize('mode',['field','pass'])
def test_padding_poison_has_no_effect_on_training_bn_or_supervised_gradients(mode):
    b=play(); actors=b['player_mask']; visible=actors[:,:,None]&b['history_mask'][:,None]
    bad=copy.deepcopy(b)
    for k in ('positions','velocities','orientation'):
        bad[k]=bad[k].masked_fill(~visible[...,None],torch.nan).requires_grad_()
    bad['static']=bad['static'].masked_fill(~actors[...,None],torch.nan).requires_grad_()
    for d in (b,bad):
        mask=d['requested_player_mask'][...,None] & (torch.arange(6)<4)
        d['target_mask']=mask; d['target']=torch.ones(1,4,6,2,dtype=torch.float64).masked_fill(~mask[...,None],torch.nan).requires_grad_()
    model=PassFrameModel(**SMALL,frame=mode).double().train(); clone=copy.deepcopy(model)
    expected=model.training_objective(b)['loss']; actual=clone.training_objective(bad)['loss']
    torch.testing.assert_close(actual,expected,rtol=0,atol=0)
    for k,v in model.named_buffers():
        assert torch.equal(v,dict(clone.named_buffers())[k]), k
    actual.backward()
    for k in ('positions','velocities','orientation'):
        assert torch.isfinite(bad[k].grad).all() and not bad[k].grad[~visible].any()
    assert not bad['static'].grad[~actors].any() and not bad['target'].grad[~mask].any()
    assert clone.field_projection.weight.grad.abs().sum()>0
    assert all(torch.isfinite(p.grad).all() for p in clone.parameters() if p.grad is not None)


@pytest.mark.parametrize('mode,displacement',[('field',[4.,8.]),('pass',[-4.,8.])])
def test_local_head_decode_and_original_physical_coordinate_huber(mode,displacement):
    # Local (1,2) * four yards = (4,8). In the 3:4 pass basis this maps to (-4,8).
    b=play(); m=PassFrameModel(**SMALL,frame=mode).double().eval()
    with torch.no_grad():
        m.backbone.head.head_mu[0].weight.zero_()
        m.backbone.head.head_mu[0].bias.copy_(torch.tensor([1.,2.]))
    disp=torch.tensor(displacement,dtype=torch.float64)
    out=m(b)
    torch.testing.assert_close(out['mean'][b['player_mask']], ((disp-b['target_mean'])/b['target_std']).expand(3,6,2))
    for k in ('raw_variance','auxiliary_mean','auxiliary_raw_variance'):
        assert not out[k].any()
    b['target_mask']=b['requested_player_mask'][...,None] & (torch.arange(6)<4)
    b['target']=((disp+torch.tensor([.25,1.])-b['target_mean'])/b['target_std']).expand(1,4,6,2).clone()
    comp=m.training_objective(b)
    expected=(.5*.25**2+.5*(1.-.25))/2 * sum(math.exp(-.03*t) for t in range(4))/4
    assert torch.equal(comp['loss'],comp['position_loss'])
    assert comp['loss'].item()==pytest.approx(expected,abs=1e-7)
    b['target_mask'][0,1,0]=False
    with pytest.raises(ValueError,match='request layout'):
        m.training_objective(b)


def test_equal_seed_and_state_schema_across_frames():
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(12); a=PassFrameModel(**SMALL,frame='pass')
        torch.random.default_generator.manual_seed(12); b=PassFrameModel(**SMALL,frame='field')
    for k,v in a.state_dict().items():
        assert torch.equal(v,b.state_dict()[k]), k
    assert torch.equal(a.field_projection.weight,b.field_projection.weight)
    assert b.field_projection.weight.shape==(2,12)


@pytest.mark.parametrize('case',['no_passer','two_receivers','empty_history','inconsistent_axes','invalid_corner',
                                'nonfinite_valid_velocity','bad_target_scale'])
def test_fail_invalid_geometry_instead_of_inventing_anchors(case):
    b=play()
    if case=='no_passer': b['static'][0,2,:4]=torch.tensor([1.,0,0,0])
    elif case=='two_receivers': b['static'][0,1,:4]=torch.tensor([0.,1,0,0])
    elif case=='empty_history': b['history_mask'].fill_(False)
    elif case=='inconsistent_axes': b['field_axes'][0,0].neg_()
    elif case=='invalid_corner': b['field_corners'][0,2,0]+=5
    elif case=='nonfinite_valid_velocity': b['velocities'][0,1,7,0]=torch.nan
    else: b['target_std'][0]=0
    with pytest.raises(ValueError): PassFrameModel(**SMALL).double()(b)


def test_forward_reads_only_required_observations():
    class Guard(dict):
        def __getitem__(self, key):
            if key in ('target','target_mask','auxiliary_target','dynamic','raw_motion'):
                raise AssertionError('Unexpected input ' + key)
            return super().__getitem__(key)
    b=play(); poison=Guard(b)
    poison.update(target=None,target_mask=None,auxiliary_target=None,dynamic=None,raw_motion=None)
    model=PassFrameModel(**SMALL).double().eval()
    assert torch.equal(model(b)['mean'],model(poison)['mean'])

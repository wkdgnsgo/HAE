import torch
import torch.nn.functional as F


def euler_sampler(
        model,
        latents,
        y,
        num_steps=20,
        heun=False,
        cfg_scale=1.0,
        guidance_low=0.0,
        guidance_high=1.0,
        path_type="linear", # not used, just for compatability
        timestep_shift=0.0,
        **kwargs,
        ):
    # setup conditioning
    if cfg_scale > 1.0:
        y_null = torch.tensor([1000] * y.size(0), device=y.device)
    _dtype = latents.dtype    
    t_steps = torch.linspace(1, 0, num_steps+1, dtype=torch.float64)
    x_next = latents.to(torch.float64)
    device = x_next.device


    if timestep_shift > 0:
        def compute_tm(t_n, timestep_shift):
            numerator = timestep_shift * t_n
            denominator = 1 + (timestep_shift - 1) * t_n
            return numerator / denominator
        t_steps = torch.tensor([compute_tm(t_n, timestep_shift) for t_n in t_steps])


    with torch.no_grad():
        for i, (t_cur, t_next) in enumerate(zip(t_steps[:-1], t_steps[1:])):
            x_cur = x_next
            if cfg_scale > 1.0 and t_cur <= guidance_high and t_cur >= guidance_low:
                model_input = torch.cat([x_cur] * 2, dim=0)
                y_cur = torch.cat([y, y_null], dim=0)
            else:
                model_input = x_cur
                y_cur = y            
            time_input = torch.ones(model_input.size(0)).to(device=device, dtype=torch.float32) * t_cur
            out = model(model_input.to(dtype=_dtype), time_input.to(dtype=_dtype), y=y_cur)
            d_cur = out[0] if isinstance(out, tuple) else out
            d_cur = d_cur.to(torch.float32)
            if cfg_scale > 1. and t_cur <= guidance_high and t_cur >= guidance_low:
                d_cur_cond, d_cur_uncond = d_cur.chunk(2)
                d_cur = d_cur_uncond + cfg_scale * (d_cur_cond - d_cur_uncond)                
            x_next = x_cur + (t_next - t_cur) * d_cur
            if heun and (i < num_steps - 1):
                if cfg_scale > 1.0 and t_cur <= guidance_high and t_cur >= guidance_low:
                    model_input = torch.cat([x_next] * 2)
                    y_cur = torch.cat([y, y_null], dim=0)
                else:
                    model_input = x_next
                    y_cur = y

                time_input = torch.ones(model_input.size(0)).to(
                    device=model_input.device, dtype=torch.float32
                    ) * t_next
                d_prime = model(
                    model_input.to(dtype=_dtype), time_input.to(dtype=_dtype), y=y_cur
                    )[0].to(torch.float32)
                if cfg_scale > 1.0 and t_cur <= guidance_high and t_cur >= guidance_low:
                    d_prime_cond, d_prime_uncond = d_prime.chunk(2)
                    d_prime = d_prime_uncond + cfg_scale * (d_prime_cond - d_prime_uncond)
                x_next = x_cur + (t_next - t_cur) * (0.5 * d_cur + 0.5 * d_prime)
                
    return x_next

@torch.no_grad()
def riemannian_heun_sampler(
        model,
        latents,
        y,
        weak_model=None,     
        ag_scale=1.4,        
        num_steps=50,
        heun=False,          
        guidance_low=0.0,
        guidance_high=1.0,
        timestep_shift=0.0,
        radius=32.0         
        ):
    
    latents = F.normalize(latents, dim=1) * radius
    _dtype = latents.dtype
    device = latents.device

    t_steps = torch.linspace(1, 0, num_steps+1, dtype=torch.float64, device=device)
    
    if timestep_shift > 0:
        t_steps = (timestep_shift * t_steps) / (1 + (timestep_shift - 1) * t_steps)

    def exp_map(x, v, dt):
        v_norm = torch.norm(v, p=2, dim=1, keepdim=True)
        theta = torch.abs(dt) * v_norm / radius
        v_dir = v / (v_norm + 1e-8)
        
        if dt < 0:
            v_dir = -v_dir

        return x * torch.cos(theta) + v_dir * radius * torch.sin(theta)

    def get_velocity(x, t, y_cond):
        time_input = torch.ones(x.size(0), device=device, dtype=torch.float64) * t

        # Auto-Guidance Mode
        if weak_model is not None and guidance_low <= t <= guidance_high:
            d_strong = model(x.to(dtype=_dtype), time_input.to(dtype=_dtype), y=y_cond).to(torch.float64)
            if isinstance(d_strong, tuple): d_strong = d_strong[0]
            
            d_weak = weak_model(x.to(dtype=_dtype), time_input.to(dtype=_dtype), y=y_cond).to(torch.float64)
            if isinstance(d_weak, tuple): d_weak = d_weak[0]
            
            out = d_weak + ag_scale * (d_strong - d_weak)
            
        # No Guidance Mode
        else:
            out = model(x.to(dtype=_dtype), time_input.to(dtype=_dtype), y=y_cond).to(torch.float64)
            if isinstance(out, tuple): out = out[0]

        # Tangent Projection
        n_vec = F.normalize(x, dim=1)
        out_radial = torch.sum(out * n_vec, dim=1, keepdim=True) * n_vec
        out_tangent = out - out_radial
        
        return out_tangent

    x_next = latents.to(torch.float64)
    
    for i, (t_cur, t_next) in enumerate(zip(t_steps[:-1], t_steps[1:])):
        dt = t_next - t_cur 
        x_cur = x_next

        d_cur = get_velocity(x_cur, t_cur, y)
        x_prime = exp_map(x_cur, d_cur, dt)

        if heun and (i < num_steps - 1):
            d_prime = get_velocity(x_prime, t_next, y)

            dot_w_x = torch.sum(d_prime * x_cur, dim=1, keepdim=True)
            dot_x_y = torch.sum(x_cur * x_prime, dim=1, keepdim=True)
            denominator = (radius**2 + dot_x_y).clamp(min=1e-5)
            
            d_prime_pt = d_prime - (dot_w_x / denominator) * (x_cur + x_prime)
            d_avg = 0.5 * (d_cur + d_prime_pt)
            
            x_next = exp_map(x_cur, d_avg, dt)
        else:
            x_next = x_prime
        
        x_next = F.normalize(x_next, dim=1) * radius

    return x_next
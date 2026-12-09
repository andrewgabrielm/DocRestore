Winning DocRestore VAE: hires_lat8 (seed 42, 9,601 parameters).
Load only trusted files:
  import torch, importlib.util
  spec = importlib.util.spec_from_file_location("winner", "docrestore_winner.py"); mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
  ck = torch.load("winner_vae.pt", map_location="cpu", weights_only=True)
  model = mod.BUILDERS[ck["builder"]](); model.load_state_dict(ck["state"]); model.eval()
  restored = mod.restore_document(gray_uint8_page, model, ck["config"]["patch_size"], ck["config"]["stride"])

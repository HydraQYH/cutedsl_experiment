import torch
import cutlass
import cutlass.cute as cute
from cutlass.cute.runtime import from_dlpack
from typing import Tuple, List

@cute.jit
def cute_premute(
  t: cute.Tensor,
  shape: cutlass.Constexpr[Tuple[int, ...]],
  order: cutlass.Constexpr[Tuple[int, ...]]
):
  """
  创建坐标空间的映射——假设原Tensor的Shape为(A, B, C)，我们希望将其permute为(C, A, B)，
  那么我们需要创建一个坐标映射，将坐标(c, a, b)映射为(a, b, c)，这个其实很简单：
  (A, B, C):(1, A, A*B) -> offset <- (C, A, B):(A*B, 1, A)
  (A, B, C):(1, A, A*B)将(a, b, c)映射为offset，
  (C, A, B):(A*B, 1, A)将(c, a, b)映射为同一个offset，
  因此我们仅需执行：cute.composition(Tensor, (C, A, B):(A*B, 1, A))
  """
  proj_layout = cute.make_ordered_layout(shape, order)
  permute_tensor = cute.composition(t, proj_layout)
  print(permute_tensor)
  return permute_tensor

def permute(x: torch.Tensor, order: Tuple[int, ...]):
  shape = []
  for o in order:
    shape.append(x.shape[o])
  shape = (*shape,)

  # Static Layout
  x_cute_tensor = from_dlpack(x)
  cute_premute(x_cute_tensor, shape, order)

if __name__ == '__main__':
  x = torch.empty_strided((3, 4, 6, 2), (48, 12, 2, 1), device=torch.device("cuda"), dtype=torch.bfloat16)
  permute(x, (3, 1, 2, 0))
  x_permute = torch.permute(x, (3, 1, 2, 0))
  print(x_permute.shape)
  print(x_permute.stride())

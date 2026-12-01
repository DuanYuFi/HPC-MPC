// ABY3: "hal.mul_aa"(%arg0, %arg1)
// ABY3: %[[CB:[0-9]+]] = "hal.a2b"(%0)
// ABY3: %[[DB:[0-9]+]] = "hal.a2b"(%arg2)
// ABY3: "hal.and_bb"(%[[CB]], %[[DB]])
// ABY3: "hal.xor_bb"(%[[CB]], %[[DB]])
// ABY3: "hal.mul_a1b"(%arg0, %arg3)
// MIN: "hal.mul_aa"(%arg0, %arg1)
// MIN: "hal.a2b"(%0)
// MIN: "hal.a2b"(%arg2)
// MIN: "hal.and_bb"
// MIN: "hal.xor_bb"
// MIN: %[[PA:[0-9]+]] = "hal.b2a"(%arg3)
// MIN: "hal.mul_aa"(%arg0, %[[PA]])
func.func @main(%a: tensor<4x!pphlo.secret<i32>>, %b: tensor<4x!pphlo.secret<i32>>, %d: tensor<4x!pphlo.secret<i32>>, %p: tensor<4x!pphlo.secret<i1>>) -> (tensor<4x!pphlo.secret<i32>>, tensor<4x!pphlo.secret<i32>>, tensor<4x!pphlo.secret<i32>>, tensor<4x!pphlo.secret<i32>>) {
  %c = pphlo.multiply %a, %b : tensor<4x!pphlo.secret<i32>>
  %e = pphlo.and %c, %d : tensor<4x!pphlo.secret<i32>>
  %f = pphlo.xor %c, %d : tensor<4x!pphlo.secret<i32>>
  %g = "pphlo.multiply"(%a, %p) : (tensor<4x!pphlo.secret<i32>>, tensor<4x!pphlo.secret<i1>>) -> tensor<4x!pphlo.secret<i32>>
  return %c, %e, %f, %g : tensor<4x!pphlo.secret<i32>>, tensor<4x!pphlo.secret<i32>>, tensor<4x!pphlo.secret<i32>>, tensor<4x!pphlo.secret<i32>>
}

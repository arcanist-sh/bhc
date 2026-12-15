-- Foreign.C.Types as newtypes with numeric instances (closure model):
-- arithmetic, bounds, show (a negative one in parentheses), conversion.
import Foreign.C.Types
main :: IO ()
main = do
  let a = 5 :: CInt
  print (a + 3, maxBound :: CInt, fromIntegral a + (1 :: Int), [Just (-2 :: CLong)])
  print (0 :: CBool, (3.5 :: CDouble) / 2, minBound :: CUChar)

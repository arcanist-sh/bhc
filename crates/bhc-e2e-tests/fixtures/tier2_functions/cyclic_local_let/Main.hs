-- A local recursive binding that builds cyclic data (#182): the cell is
-- allocated before its fields, so the tail is the cell itself.
import Data.Function (fix)

data Ring = Ring Int Ring

walk :: Int -> Ring -> [Int]
walk 0 _ = []
walk n (Ring v next) = v : walk (n - 1) next

main :: IO ()
main = do
  print (take 5 (let xs = 1 : xs in xs))
  print (take 4 (fix (7 :)))
  print (fix (\rec n -> if n <= 1 then 1 else n * rec (n - 1)) (5 :: Int))
  let ys = 2 : ys :: [Int]
  print (take 3 ys)
  let r = Ring 1 (Ring 2 r)
  print (walk 5 r)

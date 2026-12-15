-- A class method with type variables of its own (`fromG :: f a -> Integer`)
-- is checked at the class's type in an instance, so a literal there takes
-- the method's type (random's GFinite: `fromGFinite = const 0`).
class G f where
  fromG :: f a -> Integer
  size :: f a -> Int

instance G Maybe where
  fromG = const 0
  size = maybe 0 (const 1)

instance G [] where
  fromG xs = 2 ^ length xs
  size = length

main :: IO ()
main = do
  print (fromG (Just True), fromG "abc" * 10 ^ (20 :: Int))
  print (size (Just 'x'), size [1, 2, 3 :: Int])

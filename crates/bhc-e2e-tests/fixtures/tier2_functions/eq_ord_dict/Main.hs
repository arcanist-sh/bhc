-- Eq and Ord at type variables through descriptor-backed dictionaries
-- (spec/BHC-BRIEF-0011 step 2): library functions, compare at a compound
-- type with a variable, Eq through an Ord context, a user-class instance
-- with an Eq context.
import Lib

data C = R | G | B deriving (Eq, Ord, Show)

data P = P Int String deriving (Eq, Ord, Show)

viaOrd :: Ord a => a -> a -> Bool
viaOrd x y = x /= y && min x y < max x y

main :: IO ()
main = do
  print (member' (3 :: Int) [1, 2, 3])
  print (member' "b" ["a", "c"])
  print (member' G [R, B])
  print (maxOf (0 :: Int) [3, 9, 2])
  print (maxOf (P 0 "") [P 1 "b", P 1 "c", P 0 "z"])
  print (sortPair ('z', 'a'))
  print (sortPair (G, R))
  print (cmpLists [Just (1 :: Int), Nothing] [Just 1, Just 2])
  print (cmpLists [Just "b"] [Just "a", Nothing])
  print (insertSorted (5 :: Int) [1, 3, 7, 9])
  print (insertSorted B [R, G])
  print (geq (Wrap (P 1 "x")) (Wrap (P 1 "x")))
  print (geq (Wrap [R]) (Wrap [G]))
  print (viaOrd (2.5 :: Double) 1.0)
  print (viaOrd R R)

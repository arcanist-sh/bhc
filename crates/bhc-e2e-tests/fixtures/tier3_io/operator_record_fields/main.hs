{-# LANGUAGE RecordWildCards, NamedFieldPuns #-}
module Main where
infixl 6 <+>
data V a = V { (<+>) :: a -> a -> a, zero :: a }
data T = T { (|>), (%) :: Int, name :: String } deriving (Show, Read, Eq, Ord)
add :: V a -> a -> a -> a
add V { (<+>) = f } = f
sumV :: V a -> [a] -> a
sumV V { .. } = foldr (<+>) zero
main :: IO ()
main = do
  let v = V { (<+>) = (+), zero = 0 :: Int }
  print (add v 1 2, (<+>) v 3 4, sumV v [1, 2, 3])
  print (sumV v { (<+>) = (-) } [10, 2, 3])
  let t = T { (|>) = 1, (%) = -2, name = "n" }
  print t
  print (t { (%) = 5 } > t, (|>) t)
  print (read (show t) == t)
  print (read "T{(|>)=1,(%)=3,name=\"x\"}" :: T)

{-# LANGUAGE QuantifiedConstraints, RankNTypes, ViewPatterns, PatternSynonyms #-}
-- A quantified constraint in a class or function context parses (it is
-- dropped: bhc does not reason with it), as transformers-compat's `class
-- (forall a. Eq a => GEq (t a)) => GEq1 t`; a view pattern's function may be
-- a lambda (th-abstraction's `((\() -> True) -> False)`).
class (forall a. Eq a => Eq (t a)) => Wrapped t where
  unwrapEq :: t Int -> t Int -> Bool

newtype Box a = Box a deriving Eq

instance Wrapped Box where
  unwrapEq x y = x == y

both :: (Show a, forall b. Show b => Show (f b)) => f a -> a -> String
both _ a = show a

pattern Never :: ()
pattern Never <- ((\() -> True) -> False)

isBig :: Int -> String
isBig ((\n -> n > 10) -> True) = "big"
isBig ((`div` 2) -> h) = "half " ++ show h

main :: IO ()
main = do
  print (unwrapEq (Box 1) (Box 1), unwrapEq (Box 1) (Box 2))
  putStrLn (both (Just 'x') 'y')
  putStrLn (isBig 20)
  putStrLn (isBig 6)
  putStrLn (case () of { Never -> "never"; _ -> "always" })

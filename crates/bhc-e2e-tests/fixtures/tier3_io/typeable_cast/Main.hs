{-# LANGUAGE ScopedTypeVariables #-}
-- Data.Typeable's cast, gcast and gcast1, at known types and through
-- Typeable dictionaries (#185).
import Data.Typeable

f :: Typeable a => a -> Maybe Int
f x = cast x

g :: (Typeable a, Typeable b) => a -> Maybe b
g = cast

h :: Typeable a => a -> Maybe [Int]
h x = cast [x]

data T = T deriving Show

newtype Box a = Box [a] deriving Show
newtype Pack a = Pack [a] deriving Show

cast1 :: forall t t' a. (Typeable t, Typeable t') => Maybe (t a) -> Maybe (Maybe (t' a))
cast1 x = gcast1 x

main :: IO ()
main = do
  print (f (3 :: Int), fmap (const ()) (f T))
  print (cast 'x' :: Maybe Char, cast 'x' :: Maybe Int)
  print (g (Just (1 :: Int)) :: Maybe (Maybe Int))
  print (fmap (const ()) (g (Just (1 :: Int)) :: Maybe (Maybe Bool)))
  print (g "hi" :: Maybe String)
  print (g [T] :: Maybe [T])
  print (h (5 :: Int), h 'c')
  print (gcast1 (Just (Box "ab")) :: Maybe (Maybe (Box Char)))
  print (gcast1 (Just (Box "ab")) :: Maybe (Maybe (Pack Char)))
  print (cast1 (Just (Box "x")) :: Maybe (Maybe (Box Char)))
  print (cast1 (Just (Box "x")) :: Maybe (Maybe (Pack Char)))
  print (gcast (Just 'c') :: Maybe (Maybe Char))

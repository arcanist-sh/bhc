{-# LANGUAGE ExistentialQuantification, GADTs, ScopedTypeVariables #-}
module Main where
import Data.Typeable
import Data.Maybe (mapMaybe)
data T = forall a. (Typeable a, Show a) => T a
get :: Typeable b => T -> Maybe b
get (T a) = cast a
getD :: Typeable b => Maybe T -> Maybe b
getD m = do
  T a <- m
  cast a
data Comp where Comp :: (Typeable c, Eq c, Show c) => c -> Comp
instance Eq Comp where
  Comp a == Comp b = cast a == Just b
instance Show Comp where
  showsPrec d (Comp c) = showParen (d > 10) (showString "Comp " . showsPrec 11 c)
class (Typeable m, Show m) => Msg m where
  name :: m -> String
  name m = show (typeOf m)
data Ping = Ping Int deriving (Show, Eq)
data Quit = Quit deriving (Show, Eq)
instance Msg Ping
instance Msg Quit where name _ = "quit!"
data AnyMsg = forall m. Msg m => AnyMsg m
fromAny :: Msg m => AnyMsg -> Maybe m
fromAny (AnyMsg m) = cast m
descr :: AnyMsg -> String
descr (AnyMsg m) = name m ++ ":" ++ show m
main :: IO ()
main = do
  print (get (T 'x') :: Maybe Char, get (T 'x') :: Maybe Int, getD (Just (T "s")) :: Maybe String)
  print [Comp 'a' == Comp 'a', Comp 'a' == Comp "a", Comp (1 :: Int) == Comp (2 :: Int)]
  print (Just (Comp [Just True]))
  let ms = [AnyMsg (Ping 1), AnyMsg Quit, AnyMsg (Ping 2)]
  mapM_ (putStrLn . descr) ms
  print (mapMaybe fromAny ms :: [Ping])
  print (mapMaybe fromAny ms :: [Quit])

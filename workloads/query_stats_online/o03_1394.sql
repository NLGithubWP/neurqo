SELECT COUNT(*) FROM comments as c, postHistory as ph WHERE c.UserId = ph.UserId AND c.Score=0 AND ph.CreationDate<='2013-05-03 11:54:30'::timestamp AND ph.PostHistoryTypeId=2;

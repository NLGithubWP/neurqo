SELECT COUNT(*) FROM comments as c, postHistory as ph WHERE c.UserId = ph.UserId AND c.Score=0 AND ph.CreationDate>='2013-07-28 11:01:31'::timestamp AND ph.PostHistoryTypeId=1;
